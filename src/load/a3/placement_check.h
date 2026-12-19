#pragma once

#include "../../common/alert.h"
#include <cstring>
#include <vector>
#include <chrono>

// Track placement checks and mismatches for one model load.
static std::vector<int> a3_alerted_layer_ids;
static int a3_checked_count = 0;
static int a3_detected_count = 0;
static long long a3_detect_total_ns = 0;
static int a3_timed_count = 0;

// Keep one placement record per layer.
namespace a3_quiet {
static const unsigned limit = 1024;
static const unsigned name_capacity = 96;

struct check_record {
    bool seen = false, mismatch = false;
    int expected = 0, original = 0, actual = 0;
    long long ns = 0;
    char name[name_capacity] = {};
};

static check_record checks[limit];
static bool invalid = false, emitted = false;

static bool name_copy(char *target, const char *source) {
    if (!source) {
        invalid = true;
        return false;
    }
    const size_t count = std::strlen(source);
    if (count >= name_capacity) {
        invalid = true;
        return false;
    }
    std::memcpy(target, source, count + 1);
    return true;
}

static bool index_ok(int layer) {
    if (layer < 0 || static_cast<unsigned>(layer) >= limit) {
        invalid = true;
        return false;
    }
    return true;
}

static void capture_check(int layer, const char *name, int expected, int original, int actual,
                          bool mismatch, long long ns) {
    if (!index_ok(layer))
        return;
    auto &r = checks[layer];
    if (r.seen || ns < 0 || !name_copy(r.name, name)) {
        invalid = true;
        return;
    }
    r.seen = true;
    r.expected = expected;
    r.original = original;
    r.actual = actual;
    r.mismatch = mismatch;
    r.ns = ns;
}
} // namespace a3_quiet

// Check each candidate attention-output tensor against its authorized policy.
// Both the original and effective policy levels must match.
// Record the layer before rejecting a mismatch.
static void trustinfer_a3_check_policy(int layer, const char *tensor_name, int expected_level,
                                       int original_level, int actual_level,
                                       bool a3_detect_enabled) {
    if (a3_detect_enabled) {
        const auto detect_start = std::chrono::steady_clock::now();

        const bool mismatch = original_level != expected_level || actual_level != expected_level;

        ++a3_checked_count;

        if (mismatch) {
            ++a3_detected_count;
            a3_alerted_layer_ids.push_back(layer);
        }

        const long long elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - detect_start)
                                         .count();

        a3_detect_total_ns += elapsed_ns;
        ++a3_timed_count;

        a3_quiet::capture_check(layer, tensor_name, expected_level, original_level, actual_level,
                                mismatch, elapsed_ns);
        if (mismatch) {
            trustinfer::reject_load("A3", "Placement policy mismatch",
                                    "layer=%d expected=%d original=%d effective=%d", layer,
                                    expected_level, original_level, actual_level);
        }
        if (a3_quiet::invalid) {
            trustinfer::reject_load("A3", "Invalid placement evidence", "layer=%d", layer);
        }
    }
}
