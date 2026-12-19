// A4 verifies sampled FFN results on both the CPU and the GPU.
#pragma once

#include "../../common/alert.h"
#include <cstdint>

struct a4_layer {
    int index;
    const char *id;
};

struct a4_gpu_config {
    uint64_t seed;
    double rate;
    float atol;
    float rtol;
};

static bool trustinfer_a4_valid_layer(const a4_layer &layer) {
    return layer.index >= 0 && layer.id && *layer.id;
}

static uint64_t trustinfer_a4_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t trustinfer_a4_name_key(const char *name, uint64_t seed) {
    uint64_t key = seed;
    for (const char *p = name; *p != '\0'; ++p) {
        key = trustinfer_a4_mix64(key ^ static_cast<uint64_t>(static_cast<unsigned char>(*p)));
    }
    return key;
}

// Install both branches in the host, which may share the CUDA translation unit.
#if !defined(__CUDACC__) || defined(TRUSTINFER_A4_HOST)
#include "../../common/sha256.h"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

static bool a4_detect_enabled = false;
static bool a4_policy_loaded = false;
static double a4_abs_tolerance = 0.0;
static double a4_rel_tolerance = 0.0;
static float a4_gpu_abs_tolerance = 0.0f;
static float a4_gpu_rel_tolerance = 0.0f;

static bool trustinfer_a4_parse_nonnegative(const std::string &value, double *output) {
    if (output == nullptr || value.empty() || value.find('\0') != std::string::npos) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const double parsed = std::strtod(value.c_str(), &end);
    if (end == value.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(parsed) ||
        parsed < 0.0) {
        return false;
    }
    *output = parsed;
    return true;
}

// Authenticate the policy bytes before accepting either branch's tolerances.
static bool trustinfer_a4_load_policy(const char *path, const char *expected_sha256) {
    a4_detect_enabled = false;
    a4_policy_loaded = false;
    if (path == nullptr || path[0] == '\0' || expected_sha256 == nullptr ||
        std::strlen(expected_sha256) != 64) {
        return false;
    }
    for (size_t i = 0; i < 64; ++i) {
        const char ch = expected_sha256[i];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) {
            return false;
        }
    }

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0 || size > 4096) {
        return false;
    }
    file.seekg(0, std::ios::beg);
    std::string raw(static_cast<size_t>(size), '\0');
    file.read(&raw[0], static_cast<std::streamsize>(size));
    if (!file || trustinfer_crypto::sha256_hex(raw.data(), raw.size()) != expected_sha256) {
        return false;
    }

    std::istringstream fields(raw);
    std::string version, atol_text, rtol_text, gpu_atol_text, gpu_rtol_text, extra;
    if (!(fields >> version >> atol_text >> rtol_text >> gpu_atol_text >> gpu_rtol_text) ||
        version != "TRUSTINFER_A4_TOLERANCE_V2" || (fields >> extra)) {
        return false;
    }
    double atol = 0.0;
    double rtol = 0.0;
    if (!trustinfer_a4_parse_nonnegative(atol_text, &atol) ||
        !trustinfer_a4_parse_nonnegative(rtol_text, &rtol) || (atol == 0.0 && rtol == 0.0)) {
        return false;
    }
    double gpu_atol = 0.0, gpu_rtol = 0.0;
    if (!trustinfer_a4_parse_nonnegative(gpu_atol_text, &gpu_atol) ||
        !trustinfer_a4_parse_nonnegative(gpu_rtol_text, &gpu_rtol) ||
        gpu_atol > (std::numeric_limits<float>::max)() ||
        gpu_rtol > (std::numeric_limits<float>::max)() ||
        (static_cast<float>(gpu_atol) == 0.0f && static_cast<float>(gpu_rtol) == 0.0f)) {
        return false;
    }
    a4_gpu_abs_tolerance = static_cast<float>(gpu_atol);
    a4_gpu_rel_tolerance = static_cast<float>(gpu_rtol);
    a4_abs_tolerance = atol;
    a4_rel_tolerance = rtol;
    a4_policy_loaded = true;
    return true;
}

static bool a4_observe_enabled = false;
static constexpr uint64_t A4_OBSERVE_LOG_LIMIT = 100000;

static uint64_t a4_verify_seed = 424242;
static double a4_verify_rate = 0.005;

static uint64_t a4_request_id = 0;

static std::atomic<int> a4_detected_count{0};
static std::atomic<int> a4_verified_count{0};
static std::atomic<uint64_t> a4_observe_selected{0};
static std::atomic<uint64_t> a4_observe_seen{0};

static std::atomic<long long> a4_recompute_total_us{0};
static std::atomic<int> a4_recompute_timed_count{0};
static bool a4_cache_audit_enabled = false;
static std::atomic<int> a4_cache_audit_checked{0};
static std::atomic<int> a4_name_audit_checked{0};

// Cache converted input rows only for the current sparse task on this worker.
struct a4_input_cache_entry {
    uint64_t epoch = 0;
    const uint16_t *source = nullptr;
    int n = 0;
    std::vector<float> values;
};

struct a4_input_cache_state {
    uint64_t epoch = 0;
    std::vector<a4_input_cache_entry> rows;
    uint64_t request_id = 0;
    const char *id = nullptr;
    int layer = -1;
    uint64_t verify_name_key = 0;
    uint64_t step = 0;
};

static thread_local a4_input_cache_state a4_input_cache;
static constexpr int64_t A4_MAX_CACHED_INPUT_ROWS = 512;

// A new task invalidates any converted rows left on this worker.
static bool a4_begin_sparse_compute(const a4_layer &layer, uint64_t step) {
    auto &cache = a4_input_cache;
    cache.layer = -1;
    if (!a4_detect_enabled || !trustinfer_a4_valid_layer(layer)) {
        return false;
    }
    if (++cache.epoch == 0) {
        for (auto &row : cache.rows) {
            row.epoch = 0;
        }
        cache.epoch = 1;
    }
    cache.request_id = a4_request_id;
    cache.layer = layer.index;
    cache.id = layer.id;
    cache.verify_name_key = trustinfer_a4_name_key(layer.id, a4_verify_seed);
    cache.step = step;
    return true;
}

static bool trustinfer_a4_should_verify_cached(uint64_t key, uint64_t step, int64_t neuron_idx,
                                               int64_t input_row) {
    key = trustinfer_a4_mix64(key ^ step);

    key = trustinfer_a4_mix64(key ^ static_cast<uint64_t>(input_row));

    key = trustinfer_a4_mix64(key ^ static_cast<uint64_t>(neuron_idx));

    const double u = static_cast<double>(key >> 11) * (1.0 / 9007199254740992.0);

    return u < a4_verify_rate;
}

// Expand IEEE binary16 bits, including signed zeros, subnormals and special values.
static float trustinfer_a4_fp32(uint16_t bits) {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == sizeof(uint32_t));
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    uint32_t exponent = (bits >> 10) & 0x1fu;
    uint32_t fraction = bits & 0x3ffu;
    if (exponent == 0) {
        if (fraction != 0) {
            exponent = 113;
            while ((fraction & 0x400u) == 0) {
                fraction <<= 1;
                --exponent;
            }
            fraction &= 0x3ffu;
        }
    } else {
        exponent = exponent == 31 ? 255 : exponent + 112;
    }
    const uint32_t raw = sign | (exponent << 23) | (fraction << 13);
    float result;
    std::memcpy(&result, &raw, sizeof(result));
    return result;
}

static void trustinfer_a4_convert_row(const uint16_t *source, float *dest, int n) {
    for (int i = 0; i < n; ++i) {
        dest[i] = trustinfer_a4_fp32(source[i]);
    }
}

static void trustinfer_a4_post_compute(int64_t neuron_idx, int64_t input_row, int n,
                                       const uint16_t *weight_row, const uint16_t *input_vec,
                                       const float *result) {
    auto &cache = a4_input_cache;
    if (!a4_detect_enabled || cache.layer < 0 || cache.request_id != a4_request_id ||
        neuron_idx < 0 || input_row < 0 || n <= 0 || !weight_row || !input_vec || !result) {
        return;
    }
    const char *name = cache.id;

    if (a4_cache_audit_enabled) {
        thread_local uint64_t name_audit_events = 0;
        if (++name_audit_events % 8192 == 0) {
            uint64_t direct_key = a4_verify_seed;
            for (const char *p = name; *p != '\0'; ++p) {
                direct_key = trustinfer_a4_mix64(
                    direct_key ^ static_cast<uint64_t>(static_cast<unsigned char>(*p)));
            }
            const bool direct = trustinfer_a4_should_verify_cached(
                direct_key, cache.step, neuron_idx, input_row);
            const bool cached = trustinfer_a4_should_verify_cached(
                cache.verify_name_key, cache.step, neuron_idx, input_row);
            if (direct != cached) {
                std::fprintf(stderr,
                             "[TrustInfer][A4-error] stale name selection "
                             "name=%s row=%lld neuron=%lld\n",
                             name, (long long)input_row, (long long)neuron_idx);
                std::abort();
            }
            a4_name_audit_checked.fetch_add(1);
        }
    }

    const int layer = cache.layer;

    if (trustinfer_a4_should_verify_cached(cache.verify_name_key, cache.step, neuron_idx,
                                           input_row)) {
        if (a4_observe_enabled) {
            a4_observe_selected.fetch_add(1);
        }

        const int verification_index = a4_verified_count.fetch_add(1) + 1;

        const auto recompute_start = std::chrono::steady_clock::now();

        thread_local std::vector<float> weight_f32;
        thread_local std::vector<float> uncached_input_f32;

        weight_f32.resize(n);

        trustinfer_a4_convert_row(weight_row, weight_f32.data(), n);

        const float *input_f32;
        if (input_row >= 0 && input_row < A4_MAX_CACHED_INPUT_ROWS) {
            const size_t row = static_cast<size_t>(input_row);
            if (row >= a4_input_cache.rows.size()) {
                a4_input_cache.rows.resize(row + 1);
            }
            auto &cached = a4_input_cache.rows[row];
            if (cached.epoch != a4_input_cache.epoch || cached.source != input_vec ||
                cached.n != n) {
                cached.values.resize(n);
                trustinfer_a4_convert_row(input_vec, cached.values.data(), n);
                cached.epoch = a4_input_cache.epoch;
                cached.source = input_vec;
                cached.n = n;
            }
            input_f32 = cached.values.data();
        } else {
            uncached_input_f32.resize(n);
            trustinfer_a4_convert_row(input_vec, uncached_input_f32.data(), n);
            input_f32 = uncached_input_f32.data();
        }

        // Check that the cached row still matches the current input.
        if (a4_cache_audit_enabled && verification_index % 1024 == 0) {
            thread_local std::vector<float> audit_input_f32;
            audit_input_f32.resize(n);
            trustinfer_a4_convert_row(input_vec, audit_input_f32.data(), n);
            if (std::memcmp(audit_input_f32.data(), input_f32, n * sizeof(float)) != 0) {
                std::fprintf(stderr,
                             "[TrustInfer][A4-error] stale input cache "
                             "layer=%d row=%lld neuron=%lld\n",
                             layer, (long long)input_row, (long long)neuron_idx);
                std::abort();
            }
            a4_cache_audit_checked.fetch_add(1);
        }

        double reference = 0.0;

        for (int i = 0; i < n; ++i) {
            reference += static_cast<double>(weight_f32[i]) * static_cast<double>(input_f32[i]);
        }

        const double actual = static_cast<double>(*result);

        const double abs_error = std::fabs(actual - reference);

        const double tolerance = a4_abs_tolerance + a4_rel_tolerance * std::fabs(reference);

        const auto recompute_end = std::chrono::steady_clock::now();

        const long long recompute_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                           recompute_end - recompute_start)
                                           .count();

        a4_recompute_total_us.fetch_add(recompute_us);
        a4_recompute_timed_count.fetch_add(1);

        if (a4_observe_enabled) {
            const uint64_t row = a4_observe_seen.fetch_add(1);
            if (row < A4_OBSERVE_LOG_LIMIT) {
                std::fprintf(stderr,
                             "[TrustInfer][A4-observe] "
                             "layer=%d n=%d step=%llu "
                             "reference=%.17g actual=%.17g "
                             "abs_error=%.17g\n",
                             layer, n, (unsigned long long)cache.step, reference,
                             actual, abs_error);
            }
        }

        if (a4_detect_enabled && abs_error > tolerance) {
            a4_detected_count.fetch_add(1);
            trustinfer_warn("A4", "FFN result mismatch",
                            "branch=cpu layer=%d step=%llu row=%lld neuron=%lld "
                            "abs_error=%.9g tolerance=%.9g",
                            layer, (unsigned long long)cache.step, (long long)input_row,
                            (long long)neuron_idx, abs_error, tolerance);
        }
    }
}

using a4_cpu_binding = bool (*)(decltype(&a4_begin_sparse_compute),
                                decltype(&trustinfer_a4_post_compute));
using a4_gpu_binding = bool (*)(const a4_gpu_config &config);

// The host must attach both branches before it starts processing a request.
[[nodiscard]] bool trustinfer_a4_begin_case(a4_cpu_binding bind_cpu, a4_gpu_binding bind_gpu) {
    a4_detect_enabled = false;
    if (!a4_policy_loaded || !(a4_verify_rate > 0.0 && a4_verify_rate <= 1.0) ||
        !bind_cpu || !bind_gpu) {
        return false;
    }
    if (!bind_cpu(a4_begin_sparse_compute, trustinfer_a4_post_compute) ||
        !bind_gpu({a4_verify_seed, a4_verify_rate, a4_gpu_abs_tolerance, a4_gpu_rel_tolerance})) {
        return false;
    }
    ++a4_request_id;
    a4_detected_count.store(0);
    a4_verified_count.store(0);
    a4_observe_selected.store(0);
    a4_observe_seen.store(0);
    a4_recompute_total_us.store(0);
    a4_recompute_timed_count.store(0);
    a4_cache_audit_checked.store(0);
    a4_name_audit_checked.store(0);
    a4_detect_enabled = true;
    return true;
}

#endif

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>

static __host__ __device__ uint64_t trustinfer_a4_device_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Map active GPU neurons to result slots and sample them for verification.
static __global__ void
trustinfer_a4_select_sparse_results(const float *predictor, const int32_t *row_lookup,
                                   int64_t full_neurons, int64_t gpu_neurons, int64_t input_rows,
                                   uint64_t name_key, uint64_t step, double rate, float threshold,
                                   int64_t *selected, unsigned long long *selected_count,
                                   unsigned long long *stats) {
    const int64_t slot = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= gpu_neurons * input_rows)
        return;
    const int64_t input_row = slot / gpu_neurons;
    const int64_t local_neuron = slot % gpu_neurons;
    const int64_t global_neuron = row_lookup ? row_lookup[local_neuron] : local_neuron;
    if (global_neuron < 0 || global_neuron >= full_neurons)
        return;
    if (predictor[input_row * full_neurons + global_neuron] < threshold)
        return;
    atomicAdd(&stats[0], 1ULL);
    uint64_t key = trustinfer_a4_device_mix64(name_key ^ step);
    key = trustinfer_a4_device_mix64(key ^ static_cast<uint64_t>(input_row));
    key = trustinfer_a4_device_mix64(key ^ static_cast<uint64_t>(global_neuron));
    const double u = static_cast<double>(key >> 11) * (1.0 / 9007199254740992.0);
    if (u < rate) {
        const auto index = atomicAdd(selected_count, 1ULL);
        selected[index] = slot;
        atomicAdd(&stats[1], 1ULL);
    }
}

// Recompute each selected dot product in a warp and check the GPU tolerance.
static __global__ void
trustinfer_a4_verify_sparse_results(const half *weights, const float *input, const float *result,
                                   const int32_t *row_lookup, const int64_t *selected,
                                   const unsigned long long *selected_count, int64_t input_dim,
                                   int64_t full_neurons, int64_t gpu_neurons, float atol,
                                   float rtol, bool alarm_enabled, unsigned long long *stats) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * warps_per_block;
    for (int64_t item = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
         item < static_cast<int64_t>(*selected_count); item += stride) {
        const int64_t slot = selected[item];
        const int64_t input_row = slot / gpu_neurons;
        const int64_t local_neuron = slot % gpu_neurons;
        const int64_t global_neuron = row_lookup ? row_lookup[local_neuron] : local_neuron;
        const half *weight_row = weights + local_neuron * input_dim;
        const float *input_row_data = input + input_row * input_dim;
        float partial = 0.0f;
        for (int64_t col = lane; col < input_dim; col += 32) {
            partial = fmaf(__half2float(weight_row[col]), input_row_data[col], partial);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        }
        if (lane == 0) {
            const float reference = partial;
            const float actual = result[input_row * full_neurons + global_neuron];
            const float error = fabsf(actual - reference);
            const float scaled = error / fmaxf(1.0f, fabsf(reference));
            const bool finite = isfinite(actual) && isfinite(reference);
            if (!finite)
                atomicAdd(&stats[5], 1ULL);
            if (isfinite(error)) {
                atomicMax(&stats[3], static_cast<unsigned long long>(__float_as_uint(error)));
                atomicMax(&stats[4], static_cast<unsigned long long>(__float_as_uint(scaled)));
            }
            if (alarm_enabled && (!finite || error > atol + rtol * fabsf(reference))) {
                atomicAdd(&stats[2], 1ULL);
                printf(TRUSTINFER_WARNING("A4", "FFN result mismatch")
                       "branch=gpu row=%lld neuron=%lld abs_error=%.9g tolerance=%.9g\n",
                       static_cast<long long>(input_row), static_cast<long long>(global_neuron),
                       static_cast<double>(error),
                       static_cast<double>(atol + rtol * fabsf(reference)));
            }
        }
    }
}

// Reset the six device counters once at the start of the request.
static cudaError_t trustinfer_a4_reset_gpu_stats(unsigned long long *stats, cudaStream_t stream) {
    return stats ? cudaMemsetAsync(stats, 0, 6 * sizeof(*stats), stream) : cudaErrorInvalidValue;
}

// Clear the per-launch count and run both kernels in order on the same stream.
// Keep the request counters across launches.
static cudaError_t trustinfer_a4_check_sparse_results(
    const half *weights, const float *input, const float *result, const float *predictor,
    const int32_t *row_lookup, int64_t input_dim, int64_t full_neurons, int64_t gpu_neurons,
    int64_t input_rows, const a4_layer &layer, uint64_t step, float threshold,
    const a4_gpu_config &config,
    int64_t *selected, unsigned long long *selected_count, unsigned long long *stats,
    cudaStream_t stream) {
    const double rate = config.rate;
    const float atol = config.atol, rtol = config.rtol;
    if (!trustinfer_a4_valid_layer(layer) || !std::isfinite(threshold) ||
        !weights || !input || !result || !predictor || !selected || !selected_count || !stats ||
        input_dim <= 0 || gpu_neurons <= 0 || full_neurons < gpu_neurons || input_rows <= 0 ||
        full_neurons > INT64_MAX / input_rows || input_dim > INT64_MAX / gpu_neurons ||
        input_dim > INT64_MAX / input_rows || !(rate > 0.0 && rate <= 1.0) ||
        !std::isfinite(atol) || !std::isfinite(rtol) || atol < 0.0f || rtol < 0.0f ||
        (atol == 0.0f && rtol == 0.0f)) {
        return cudaErrorInvalidValue;
    }
    const uint64_t name_key = trustinfer_a4_name_key(layer.id, config.seed);
    constexpr int threads = 128;
    const int64_t blocks = (gpu_neurons * input_rows - 1) / threads + 1;
    if (blocks > INT_MAX) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaMemsetAsync(selected_count, 0, sizeof(*selected_count), stream);
    if (status != cudaSuccess) {
        return status;
    }
    trustinfer_a4_select_sparse_results<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        predictor, row_lookup, full_neurons, gpu_neurons, input_rows, name_key, step, rate,
        threshold, selected, selected_count, stats);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    const unsigned grid = static_cast<unsigned>(blocks < 128 ? blocks : 128);
    trustinfer_a4_verify_sparse_results<<<grid, threads, 0, stream>>>(
        weights, input, result, row_lookup, selected, selected_count, input_dim, full_neurons,
        gpu_neurons, atol, rtol, true, stats);
    return cudaGetLastError();
}
#endif
