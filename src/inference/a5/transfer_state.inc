#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// Track one sampling decision per eligible host-to-device copy.
struct trustinfer_a5_infer_state {
    bool runtime = false;
    bool detect = false;
    double verify_rate = 0.01;
    uint64_t verify_seed = 424242;
    std::atomic<uint64_t> h2d_calls{0};
    std::atomic<uint64_t> eligible_calls{0};
    std::atomic<uint64_t> checked{0};
    std::atomic<uint64_t> verify_ns{0};
    std::atomic<uint64_t> verify_path_ns{0};
    std::atomic<uint64_t> detect_logs{0};

    static bool flag(const char *name) {
        const char *value = std::getenv(name);
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }

    static double rate(const char *name, double fallback) {
        const char *value = std::getenv(name);
        if (value == nullptr)
            return fallback;
        char *end = nullptr;
        const double parsed = std::strtod(value, &end);
        return end != value && *end == '\0' && std::isfinite(parsed) && parsed >= 0.0 &&
                       parsed <= 1.0
                   ? parsed
                   : fallback;
    }

    static uint64_t seed(const char *name, uint64_t fallback) {
        const char *value = std::getenv(name);
        if (value == nullptr)
            return fallback;
        char *end = nullptr;
        const unsigned long long parsed = std::strtoull(value, &end, 10);
        return end != value && *end == '\0' ? (uint64_t)parsed : fallback;
    }

    static uint64_t mix(uint64_t value) {
        value += 0x9e3779b97f4a7c15ULL;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

    static bool selected(uint64_t index, uint64_t seed_value, double fraction) {
        if (fraction <= 0.0)
            return false;
        if (fraction >= 1.0)
            return true;
        const double draw = (double)(mix(index ^ seed_value) >> 11) / 9007199254740992.0;
        return draw < fraction;
    }

    trustinfer_a5_infer_state() {
        runtime = flag("TRUSTINFER_A5_RUNTIME");
        detect = runtime && flag("TRUSTINFER_A5_DETECT");
        verify_rate = rate("TRUSTINFER_A5_VERIFY_RATE", verify_rate);
        verify_seed = seed("TRUSTINFER_A5_VERIFY_SEED", verify_seed);
    }
};

static trustinfer_a5_infer_state trustinfer_a5_infer;
