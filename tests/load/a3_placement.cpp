#include "a3/placement_check.h"
#include "test_support.h"

using fixture::require;

constexpr int cpu = 0;
constexpr int gpu = 2;

static void load(int changed_layer, int original, int effective) {
    // Isolate each load by resetting placement records and counters.
    a3_checked_count = a3_detected_count = a3_timed_count = 0;
    a3_detect_total_ns = 0;
    a3_alerted_layer_ids.clear();
    a3_quiet::invalid = false;
    for (auto &record : a3_quiet::checks) {
        record = {};
    }
    for (int layer = 0; layer < 32; ++layer) {
        const auto name = "attention-output-" + std::to_string(layer);
        const bool changed = layer == changed_layer;
        trustinfer_a3_check_policy(layer, name.c_str(), gpu, changed ? original : gpu,
                                   changed ? effective : gpu, true);
        const auto &record = a3_quiet::checks[layer];
        require(record.seen && record.name == name && record.ns >= 0 && !record.mismatch,
                "Missing clean policy evidence");
    }
}

static void expect_policy_rejection(int layer, int original, int effective) {
    fixture::expect_load_rejection([&] { load(layer, original, effective); });
    const auto &record = a3_quiet::checks[layer];
    require(!a3_quiet::invalid && record.seen && record.mismatch && record.expected == gpu &&
                record.original == original && record.actual == effective,
            "Rejection lost placement evidence");
    require(a3_detected_count == 1 && a3_alerted_layer_ids == std::vector<int>{layer},
            "Expected one alert even if both fields differ");
    require(a3_checked_count == layer + 1 && a3_timed_count == layer + 1,
            "Loader continued beyond the first mismatch");
}

int main() {
    trustinfer_a3_check_policy(0, "attention-output-0", gpu, cpu, gpu, false);
    require(a3_checked_count == 0 && !a3_quiet::checks[0].seen,
            "Disabled verification recorded a check");

    load(-1, gpu, gpu);
    require(!a3_quiet::invalid && a3_checked_count == 32 && a3_timed_count == 32 &&
                a3_detected_count == 0 && a3_alerted_layer_ids.empty(),
            "A clean load should verify every layer without an alert");

    expect_policy_rejection(3, cpu, gpu);
    expect_policy_rejection(11, gpu, cpu);
    expect_policy_rejection(31, cpu, cpu);
}
