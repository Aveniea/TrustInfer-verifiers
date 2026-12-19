#include "cpu_fixture.h"

// Check the configuration passed to the GPU without launching kernels.
static bool bind_gpu(const a4_gpu_config &config) {
    return config.seed == a4_verify_seed && config.rate == a4_verify_rate &&
           config.atol == 0.375f && config.rtol == 0.25f;
}

static void require(bool passed, const char *description) {
    if (!passed) {
        std::fprintf(stderr, "A4 test failed: %s\n", description);
        std::exit(EXIT_FAILURE);
    }
}

static void check_policy(const char *path) {
    constexpr auto digest = "1abcd43686fc52437d6fd5c1f1138fd9140482f0559282ab35748c240825fec5";
    const std::string wrong_digest(64, '0');
    require(!trustinfer_a4_load_policy(path, wrong_digest.c_str()), "incorrect policy digest");
    require(!a4_policy_loaded && !a4_detect_enabled,
            "failed authentication leaves policy unset");
    require(trustinfer_a4_load_policy(path, digest), "authenticated V2 policy");
    require(a4_policy_loaded && a4_abs_tolerance == 0.125 && a4_rel_tolerance == 0.125,
            "CPU tolerance pair");
    require(a4_gpu_abs_tolerance == 0.375 && a4_gpu_rel_tolerance == 0.25,
            "GPU tolerance pair");
}

static void check_setup(const char *path) {
    auto no_cpu = [](decltype(&a4_begin_sparse_compute), decltype(&trustinfer_a4_post_compute)) {
        return false;
    };
    auto no_gpu = [](const a4_gpu_config &) { return false; };
    a4_verify_rate = 1.0;
    require(!trustinfer_a4_begin_case(bind_cpu, bind_gpu), "policy required");
    check_policy(path);
    require(!trustinfer_a4_begin_case(nullptr, bind_gpu), "CPU binding required");
    require(!trustinfer_a4_begin_case(bind_cpu, nullptr), "GPU binding required");
    require(!trustinfer_a4_begin_case(no_cpu, bind_gpu), "CPU attachment failed");
    require(!trustinfer_a4_begin_case(bind_cpu, no_gpu), "GPU attachment failed");
    require(!a4_detect_enabled, "failed setup must leave verification inactive");
    a4_verify_rate = 0.0;
    require(!trustinfer_a4_begin_case(bind_cpu, bind_gpu), "positive sampling rate required");
    a4_verify_rate = 1.0;
    require(trustinfer_a4_begin_case(bind_cpu, bind_gpu), "both branches configured");
    require(!trustinfer_a4_load_policy(path, std::string(64, '0').c_str()), "reject bad digest");
    require(!a4_detect_enabled && !trustinfer_a4_begin_case(bind_cpu, bind_gpu),
            "failed authentication invalidates prior setup");
}

static void check_incomplete_policy(const char *path) {
    constexpr auto digest = "b3fb154a6b21f05884caf6e4503907c87f26117d61c8f39a8241af803330469a";
    check_policy("a4-policy.txt");
    require(trustinfer_a4_begin_case(bind_cpu, bind_gpu), "valid policy accepted");
    require(!trustinfer_a4_load_policy(path, digest), "missing GPU tolerance pair");
    require(!a4_detect_enabled && !a4_policy_loaded, "incomplete policy invalidates prior setup");
    require(!trustinfer_a4_begin_case(bind_cpu, bind_gpu), "no fallback to a single branch");
}

static void check_conversion() {
    // Compare every binary16 encoding with its numerical definition.
    for (unsigned raw = 0; raw <= 0xffff; ++raw) {
        const auto value = trustinfer_a4_fp32(static_cast<uint16_t>(raw));
        const int exponent = (raw >> 10) & 31;
        const int fraction = raw & 1023;
        if (exponent == 31 && fraction != 0) {
            require(std::isnan(value), "NaN conversion");
            continue;
        }
        require(std::signbit(value) == ((raw & 0x8000) != 0), "conversion preserves the sign");
        if (exponent == 31) {
            require(std::isinf(value), "infinity conversion");
            continue;
        }
        const auto magnitude = exponent == 0 ? std::ldexp(double(fraction), -24)
                                             : std::ldexp(double(1024 + fraction), exponent - 25);
        require(std::fabs(value) == magnitude, "exact binary16 conversion");
    }
}

static void check_sampling() {
    constexpr bool selected[] = {true, true,  true, false, true, false, false, false,
                                 true, false, true, true,  true, true,  false, true};
    const auto key = trustinfer_a4_name_key("layer/7/up", 424242);
    require(key == 0x7c7893c9a4d742dbULL, "stable layer key");
    a4_verify_rate = 0.5;
    for (int i = 0; i < 16; ++i) {
        require(trustinfer_a4_should_verify_cached(key, 7, i, 0) == selected[i],
                "fixed-seed selection changed");
    }
}

static void check_callback(int mismatches) {
    const a4_layer layer{7, "layer/7/up"};
    const uint16_t weights[] = {0x4000, 0xbc00};
    uint16_t input[] = {0x3c00, 0x3800};
    auto observe = [&](float actual, int64_t row = 0) {
        float result = actual;
        cpu_check(3, row, 2, weights, input, &result);
        require(actual == result, "verification preserves the observed value");
    };

    a4_verify_rate = 1.0;
    require(trustinfer_a4_begin_case(bind_cpu, bind_gpu), "both branches configured");
    require(!cpu_begin({-1, layer.id}, 7), "negative layer index rejected");
    require(!cpu_begin({7, nullptr}, 7), "missing identifier rejected");
    require(!cpu_begin({7, ""}, 7), "empty identifier rejected");
    observe(0.0f);
    require(a4_verified_count == 0, "a valid task is required");
    require(cpu_begin(layer, 7), "start task");

    // Accept values on the boundary and warn beyond it.
    observe(1.5f);
    observe(1.8125f);
    require(a4_verified_count == 2 && a4_detected_count == 0, "equality at tolerance");
    for (int row = 0; row < mismatches; ++row) {
        observe(std::nextafter(1.8125f, 2.0f), row);
    }
    require(a4_verified_count == 2 + mismatches && a4_detected_count == mismatches,
            "one float beyond tolerance");

    // The next task reuses the same input address with a different value.
    input[0] = 0x3800;
    require(cpu_begin(layer, 8), "start next task");
    observe(0.5f);
    observe(0.5f, A4_MAX_CACHED_INPUT_ROWS);
    require(a4_verified_count == 4 + mismatches && a4_detected_count == mismatches,
            "verification continued at the next step for cached and uncached rows");
    require(a4_recompute_timed_count == 4 + mismatches, "recomputation count");

    require(trustinfer_a4_begin_case(bind_cpu, bind_gpu), "both branches configured");
    observe(0.0f);
    require(a4_verified_count == 0 && a4_detected_count == 0, "request state reset");
}

int main(int argc, char **argv) {
    if (argc == 3 && std::strcmp(argv[1], "--reject-incomplete-policy") == 0) {
        check_incomplete_policy(argv[2]);
    } else if (argc == 3 && std::strcmp(argv[1], "--repeat-warnings") == 0) {
        check_policy(argv[2]);
        check_callback(21);
    } else if (argc == 2) {
        check_setup(argv[1]);
    } else if (argc == 1) {
        check_policy("a4-policy.txt");
        check_conversion();
        check_sampling();
        check_callback(1);
    } else {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
