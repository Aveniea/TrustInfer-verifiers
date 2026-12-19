// Verify sampled predictor scores with two random sign projections.
// Compare the largest normalized residual with the configured threshold.
#include "../../common/alert.h"
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TI_A6_PROJ_COUNT 2
#define TI_A6_PROJ_LAYERS 256

enum ti_a6_branch { TI_A6_CPU = 0, TI_A6_GPU = 1 };

struct ti_a6_proj_state {
    const float *weight;
    int64_t input_size;
    int64_t output_size;
    double *projected_weight;
    int8_t *signs;
};

static struct ti_a6_proj_state ti_a6_proj_layers[TI_A6_PROJ_LAYERS];
static uint64_t ti_a6_proj_seed;
static int ti_a6_sample_case;
static uint64_t ti_a6_sample_ordinal[2][TI_A6_PROJ_LAYERS];
static uint64_t ti_a6_sample_eligible[2];
static uint64_t ti_a6_sample_checked[2];
static double ti_a6_sample_rate = -1.0;
static uint64_t ti_a6_sample_seed;

// Invalid configuration or input is a caller error. Keep these checks active in release builds.
static void ti_a6_require(bool condition) {
    if (!condition) {
        fprintf(stderr, "[TrustInfer][ERROR][A6] Invalid configuration, input or verifier state\n");
        abort();
    }
}

static int64_t ti_a6_now_us(void) {
    struct timespec now;
    if (timespec_get(&now, TIME_UTC) != TIME_UTC)
        return 0;
    return (int64_t)now.tv_sec * 1000000 + now.tv_nsec / 1000;
}

static uint64_t ti_a6_proj_mix(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static int ti_a6_proj_sign(int layer, int projection, int64_t index) {
    const uint64_t x = ti_a6_proj_seed ^ (uint64_t)(layer + 1) * UINT64_C(0x9e3779b97f4a7c15) ^
                       (uint64_t)(projection + 1) * UINT64_C(0xd6e8feb86659fd93) ^
                       (uint64_t)(index + 1) * UINT64_C(0xa5a3564e27f8862d);
    return (ti_a6_proj_mix(x) & 1) ? 1 : -1;
}

// Reset call indices and counters at the start of each request.
// Track CPU and GPU calls separately.
void ti_a6_projection_set_case(int case_number) {
    ti_a6_require(case_number > 0 && ti_a6_sample_case == 0);
    if (ti_a6_sample_rate < 0) {
        const char *enabled = getenv("TRUSTINFER_A6_PROJECTION_PILOT");
        if (enabled == NULL || strcmp(enabled, "1") != 0) {
            ti_a6_sample_rate = 0;
        } else {
            const char *rate_text = getenv("TRUSTINFER_A6_PROJECTION_RATE_PCT");
            const char *seed_text = getenv("TRUSTINFER_A6_PROJECTION_SAMPLE_SEED");
            ti_a6_require(rate_text != NULL && seed_text != NULL);
            char *end = NULL;
            const double rate = strtod(rate_text, &end);
            ti_a6_require(end != rate_text && *end == '\0' && isfinite(rate) && rate >= 0 &&
                          rate <= 100);
            ti_a6_sample_rate = rate;
            end = NULL;
            const unsigned long long seed = strtoull(seed_text, &end, 10);
            ti_a6_require(end != seed_text && *end == '\0' && seed != 0);
            ti_a6_sample_seed = (uint64_t)seed;
        }
    }
    ti_a6_sample_case = case_number;
    memset(ti_a6_sample_ordinal, 0, sizeof(ti_a6_sample_ordinal));
    memset(ti_a6_sample_eligible, 0, sizeof(ti_a6_sample_eligible));
    memset(ti_a6_sample_checked, 0, sizeof(ti_a6_sample_checked));
}

void ti_a6_projection_end_case(int case_number) {
    ti_a6_require(case_number > 0 && case_number == ti_a6_sample_case);
    fprintf(
        stderr,
        "[TI-A6-SAMPLE-SUMMARY] case=%d cpu_eligible=%llu gpu_eligible=%llu cpu_checked=%llu gpu_checked=%llu\n",
        case_number, (unsigned long long)ti_a6_sample_eligible[0],
        (unsigned long long)ti_a6_sample_eligible[1], (unsigned long long)ti_a6_sample_checked[0],
        (unsigned long long)ti_a6_sample_checked[1]);
    ti_a6_sample_case = 0;
}

static bool ti_a6_valid_call(enum ti_a6_branch branch, int layer) {
    return (branch == TI_A6_CPU || branch == TI_A6_GPU) && layer >= 0 && layer < TI_A6_PROJ_LAYERS;
}

static bool ti_a6_projection_select(enum ti_a6_branch branch, int layer) {
    const char *enabled = getenv("TRUSTINFER_A6_PROJECTION_PILOT");
    if (enabled == NULL || strcmp(enabled, "1") != 0 || ti_a6_sample_case == 0 ||
        !ti_a6_valid_call(branch, layer))
        return false;

    const uint64_t ordinal = ++ti_a6_sample_ordinal[branch][layer];
    ++ti_a6_sample_eligible[branch];
    // Include the branch in the key so CPU and GPU calls are sampled independently.
    const uint64_t key = ti_a6_proj_mix(ti_a6_sample_seed ^
                                        (uint64_t)ti_a6_sample_case * UINT64_C(0x9e3779b97f4a7c15) ^
                                        (uint64_t)(layer + 1) * UINT64_C(0xd6e8feb86659fd93) ^
                                        (branch ? UINT64_C(0) : UINT64_C(0x8cb92ba72f3d8dd7)) ^
                                        ordinal * UINT64_C(0xa5a3564e27f8862d));
    const bool selected =
        (long double)key < ((long double)ti_a6_sample_rate / 100.0L) * 18446744073709551616.0L;
    if (selected)
        ++ti_a6_sample_checked[branch];
    return selected;
}

// All matrices are contiguous and row-major. Bound both byte sizes and index products.
static bool ti_a6_matrix_fits(int64_t rows, int64_t cols) {
    return rows > 0 && cols > 0 && rows <= INT64_MAX / cols &&
           (uint64_t)(rows * cols) <= SIZE_MAX / sizeof(float);
}

// Check one sampled call. The caller synchronizes device writes and provides host-readable arrays.
static void ti_a6_projection_check(enum ti_a6_branch branch, int layer, const float *weights,
                                   const float *hidden, const float *observed, int64_t inputs,
                                   int64_t outputs, int64_t rows) {
    const char *enabled = getenv("TRUSTINFER_A6_PROJECTION_PILOT");
    ti_a6_require(enabled != NULL && strcmp(enabled, "1") == 0 && ti_a6_sample_case > 0);
    ti_a6_require(ti_a6_valid_call(branch, layer) && weights && hidden && observed);
    ti_a6_require(ti_a6_matrix_fits(outputs, inputs) && ti_a6_matrix_fits(rows, inputs) &&
                  ti_a6_matrix_fits(rows, outputs) &&
                  (uint64_t)inputs <= SIZE_MAX / sizeof(double) / TI_A6_PROJ_COUNT);

    const bool gpu_branch = branch == TI_A6_GPU;
    const int64_t begin_us = ti_a6_now_us();
    if (ti_a6_proj_seed == 0) {
        // Initialize the projection seed once so cached weights and observed
        // scores use the same sign vectors. Use system randomness when the
        // caller has not supplied a seed.
        const char *fixed_seed = getenv("TRUSTINFER_A6_PROJECTION_SEED");
        if (fixed_seed != NULL) {
            ti_a6_require(*fixed_seed != '\0');
            for (const char *digit = fixed_seed; *digit != '\0'; ++digit) {
                ti_a6_require(*digit >= '0' && *digit <= '9');
            }
            errno = 0;
            char *end = NULL;
            const unsigned long long value = strtoull(fixed_seed, &end, 10);
            ti_a6_require(errno == 0 && end != fixed_seed && *end == '\0' && value != 0);
            ti_a6_proj_seed = (uint64_t)value;
            fprintf(stderr, "[TI-A6-PROJ-SEED] source=fixed_env\n");
        } else {
            FILE *random = fopen("/dev/urandom", "rb");
            ti_a6_require(random != NULL &&
                          fread(&ti_a6_proj_seed, sizeof(ti_a6_proj_seed), 1, random) == 1);
            fclose(random);
            if (ti_a6_proj_seed == 0)
                ti_a6_proj_seed = 1;
            fprintf(stderr, "[TI-A6-PROJ-SEED] source=urandom\n");
        }
    }

    struct ti_a6_proj_state *state = &ti_a6_proj_layers[layer];
    int64_t enrollment_us = 0;
    if (state->weight == NULL) {
        const int64_t enrollment_start = ti_a6_now_us();
        state->weight = weights;
        state->input_size = inputs;
        state->output_size = outputs;
        state->projected_weight =
            (double *)calloc((size_t)inputs * TI_A6_PROJ_COUNT, sizeof(double));
        state->signs = (int8_t *)malloc((size_t)outputs * TI_A6_PROJ_COUNT * sizeof(int8_t));
        ti_a6_require(state->projected_weight != NULL && state->signs != NULL);
        for (int64_t i = 0; i < outputs; ++i) {
            const float *row = weights + i * inputs;
            for (int projection = 0; projection < TI_A6_PROJ_COUNT; ++projection) {
                const int sign = ti_a6_proj_sign(layer, projection, i);
                state->signs[projection * outputs + i] = (int8_t)sign;
                double *u = state->projected_weight + projection * inputs;
                for (int64_t j = 0; j < inputs; ++j)
                    u[j] += sign * (double)row[j];
            }
        }
        enrollment_us = ti_a6_now_us() - enrollment_start;
        fprintf(stderr,
                "[TI-A6-PROJ-ENROLL] layer=%d inputs=%lld outputs=%lld enrollment_us=%lld\n",
                layer, (long long)inputs, (long long)outputs, (long long)enrollment_us);
    } else {
        ti_a6_require(state->weight == weights && state->input_size == inputs &&
                      state->output_size == outputs);
    }

    double max_residual = 0;
    double max_abs_delta = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const float *y = observed + row * outputs;
        const float *h = hidden + row * inputs;
        double scale = 1;
        double lhs[TI_A6_PROJ_COUNT] = {0};
        for (int64_t i = 0; i < outputs; ++i) {
            const double value = (double)y[i];
            scale += fabs(value);
            for (int projection = 0; projection < TI_A6_PROJ_COUNT; ++projection)
                lhs[projection] += state->signs[projection * outputs + i] * value;
        }
        for (int projection = 0; projection < TI_A6_PROJ_COUNT; ++projection) {
            const double *u = state->projected_weight + projection * inputs;
            double rhs = 0;
            for (int64_t j = 0; j < inputs; ++j)
                rhs += u[j] * (double)h[j];
            const double delta = fabs(lhs[projection] - rhs);
            if (delta / scale > max_residual)
                max_residual = delta / scale;
            if (delta > max_abs_delta)
                max_abs_delta = delta;
        }
    }
    const char *threshold_text = getenv("TRUSTINFER_A6_PROJECTION_THRESHOLD");
    if (threshold_text != NULL) {
        char *threshold_end = NULL;
        const double threshold = strtod(threshold_text, &threshold_end);
        ti_a6_require(threshold_end != threshold_text && *threshold_end == '\0' && threshold > 0 &&
                      threshold < HUGE_VAL);
        if (max_residual > threshold) {
            trustinfer_warn("A6", "Predictor score mismatch",
                            "branch=%s layer=%d case=%d norm_residual=%.9g threshold=%.9g",
                            gpu_branch ? "gpu" : "cpu", layer, ti_a6_sample_case, max_residual,
                            threshold);
        }
    }
    fprintf(stderr,
            "[TI-A6-PROJ] layer=%d branch=%s rows=%lld norm_residual=%.9g abs_delta=%.9g "
            "verify_us=%lld enrollment_us=%lld\n",
            layer, gpu_branch ? "gpu" : "cpu", (long long)rows, max_residual, max_abs_delta,
            (long long)(ti_a6_now_us() - begin_us - enrollment_us), (long long)enrollment_us);
}

// Drop cached projections and configuration before releasing the trusted weights.
void ti_a6_projection_release(void) {
    ti_a6_require(ti_a6_sample_case == 0);
    for (int i = 0; i < TI_A6_PROJ_LAYERS; ++i) {
        struct ti_a6_proj_state *state = &ti_a6_proj_layers[i];
        free(state->projected_weight);
        free(state->signs);
        const struct ti_a6_proj_state empty = {0};
        *state = empty;
    }
    ti_a6_proj_seed = 0;
    ti_a6_sample_rate = -1.0;
    ti_a6_sample_seed = 0;
}
