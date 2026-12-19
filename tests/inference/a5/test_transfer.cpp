#include "inference/a5/transfer_hook.inc"
#include <array>
#include <stdexcept>

namespace {

using trustinfer::a5::check_copy;
using trustinfer::a5::copy_view;
using trustinfer::a5::status;

void require(bool ok, const char *message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void check_sampling() {
    constexpr bool expected[] = {false, false, true, true, true, false, false, true};
    uint64_t index = 0;
    for (bool choice : expected) {
        ++index;
        require(!trustinfer_a5_infer_state::selected(index, 424242, 0.0),
                "Zero rate selected a call");
        require(trustinfer_a5_infer_state::selected(index, 424242, 1.0), "Full rate missed a call");
        require(trustinfer_a5_infer_state::selected(index, 424242, 0.25) == choice,
                "Seeded sample changed");
    }
}

void check_transfers(uint64_t mismatches) {
    auto &state = trustinfer_a5_infer;
    const char source[] = {'a', 'b', '-', 'c', 'd', '-'};
    copy_view view{source, sizeof(source), 2, 2, 3, "sample"};
    std::array<char, 4> destination{};
    int copies = 0, syncs = 0;
    int fail_copy = 0, fail_sync = 0;
    bool mismatch = false;
    auto upload = [&](const void *src, size_t bytes) {
        require(bytes == destination.size(), "Incorrect packed length");
        if (++copies == fail_copy)
            return 1;
        std::memcpy(destination.data(), src, bytes);
        return 0;
    };
    auto readback = [&](void *dst, size_t bytes) {
        require(bytes == destination.size(), "Incorrect readback length");
        if (++copies == fail_copy)
            return 1;
        std::memcpy(dst, destination.data(), bytes);
        if (mismatch)
            static_cast<char *>(dst)[bytes - 1] = 'X';
        return 0;
    };
    auto sync = [&]() { return ++syncs == fail_sync ? 2 : 0; };
    auto run = [&]() { return check_copy(view, upload, readback, sync); };

    state.runtime = false;
    require(run().outcome == status::skipped, "Inactive checker should skip the call");
    state.runtime = true;
    state.detect = true;
    state.verify_rate = 0.0;
    view.host_to_device = false;
    require(run().outcome == status::skipped, "Wrong direction");
    view.host_to_device = true;
    view.contiguous_elements = false;
    require(run().outcome == status::skipped, "Strided block was selected");
    view.contiguous_elements = true;
    require(run().outcome == status::skipped, "Unsampled call took the verification path");
    require(state.h2d_calls == 2 && state.eligible_calls == 1 && copies == 0,
            "Incorrect eligibility");

    state.verify_rate = 1.0;
    view.source_bytes = 4;
    require(run().outcome == status::invalid_layout, "Truncated source");
    view.source_bytes = sizeof(source);
    view.rows = SIZE_MAX;
    require(run().outcome == status::invalid_layout && copies == 0, "Overflowing layout");
    view.rows = 2;
    const auto clean = run();
    require(clean.outcome == status::checked && !clean.mismatch, "Copy failed");
    require(copies == 2 && syncs == 2, "Missing copy or synchronization");
    require(destination == std::array<char, 4>{'a', 'b', 'c', 'd'}, "Incorrect row packing");
    require(state.checked == 1 && state.detect_logs == 0, "Unexpected mismatch on matching bytes");

    mismatch = true;
    for (uint64_t i = 0; i < mismatches; ++i) {
        const auto result = run();
        require(result.outcome == status::checked && result.mismatch && result.error == 0,
                "Mismatch must warn and preserve transfer status");
    }
    require(state.checked == 1 + mismatches && state.detect_logs == mismatches,
            "Final-byte mismatch went undetected");
    mismatch = false;
    require(run().outcome == status::checked, "Copy after warning failed");
    require(state.checked == 2 + mismatches && state.detect_logs == mismatches,
            "A clean transfer after a warning should still be checked");

    for (int step : {1, 2}) {
        fail_copy = copies + step;
        const auto copy_error = run();
        require(copy_error.outcome == status::backend_error && copy_error.error == 1,
                "Lost copy error");
        fail_copy = 0;
        fail_sync = syncs + step;
        const auto sync_error = run();
        require(sync_error.outcome == status::backend_error && sync_error.error == 2,
                "Lost synchronization error");
        fail_sync = 0;
    }
    require(state.checked == 2 + mismatches && state.detect_logs == mismatches,
            "Failed transfer counted as verified");
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--config") == 0) {
            const auto &state = trustinfer_a5_infer;
            require(state.runtime && state.detect, "A5 verification is disabled");
            require(state.verify_rate == 0.125 && state.verify_seed == 127,
                    "A5 runtime settings were not loaded");
            return 0;
        }
        check_sampling();
        check_transfers(argc == 2 && std::strcmp(argv[1], "--repeat-warnings") == 0 ? 9 : 1);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
