#pragma once

#include "../../common/alert.h"
#include "transfer_state.inc"
#include <chrono>
#include <cstring>
#include <vector>

namespace trustinfer::a5 {

struct copy_view {
    const void *source;
    size_t source_bytes;
    size_t rows;
    size_t row_bytes;
    size_t row_stride;
    const char *label;
    bool contiguous_elements = true;
    bool host_to_device = true;
};

enum class status { skipped, checked, invalid_layout, backend_error };

struct result {
    status outcome;
    int error = 0;
    bool mismatch = false;
};

// The caller owns the destination. Only a skipped call needs the ordinary copy path.
template <class Upload, class Readback, class Synchronize>
[[nodiscard]] static result check_copy(const copy_view &copy, Upload upload, Readback readback,
                                       Synchronize synchronize,
                                       trustinfer_a5_infer_state &state = trustinfer_a5_infer) {
    if (!state.runtime || !copy.host_to_device) {
        return {status::skipped};
    }
    ++state.h2d_calls;
    if (!copy.contiguous_elements || copy.rows == 0 || copy.row_bytes == 0) {
        return {status::skipped};
    }

    // Bound the final source row and the packed size before doing pointer arithmetic.
    if (!copy.source || copy.row_bytes > copy.source_bytes || copy.row_stride < copy.row_bytes ||
        copy.rows - 1 > (copy.source_bytes - copy.row_bytes) / copy.row_stride) {
        return {status::invalid_layout};
    }
    const uint64_t index = state.eligible_calls.fetch_add(1) + 1;
    if (!state.detect || !state.selected(index, state.verify_seed, state.verify_rate)) {
        return {status::skipped};
    }

    // Retain every payload byte of the selected call, excluding row padding.
    using clock = std::chrono::steady_clock;
    const auto path_start = clock::now();
    const size_t bytes = copy.rows * copy.row_bytes;
    const auto *source = static_cast<const uint8_t *>(copy.source);
    std::vector<uint8_t> expected(bytes);
    for (size_t row = 0; row < copy.rows; ++row) {
        std::memcpy(expected.data() + row * copy.row_bytes, source + row * copy.row_stride,
                    copy.row_bytes);
    }

    // Finish each transfer before reusing its buffers or comparing the results.
    int error = upload(static_cast<const void *>(expected.data()), bytes);
    if (error == 0) {
        error = synchronize();
    }
    if (error != 0) {
        return {status::backend_error, error};
    }

    const auto start = clock::now();
    std::vector<uint8_t> received(bytes);
    error = readback(received.data(), bytes);
    if (error == 0) {
        error = synchronize();
    }
    if (error != 0) {
        return {status::backend_error, error};
    }

    const bool mismatch = std::memcmp(expected.data(), received.data(), bytes) != 0;
    const auto end = clock::now();
    using ns = std::chrono::nanoseconds;
    state.verify_ns += std::chrono::duration_cast<ns>(end - start).count();
    state.verify_path_ns += std::chrono::duration_cast<ns>(end - path_start).count();
    ++state.checked;
    if (mismatch) {
        ++state.detect_logs;
        char label[96];
        trustinfer_warn("A5", "Transfer payload mismatch",
                        "direction=cpu_to_gpu call=%llu tensor=%s bytes=%zu",
                        static_cast<unsigned long long>(index),
                        trustinfer_label(copy.label, label, sizeof(label)), bytes);
    }
    return {status::checked, 0, mismatch};
}

} // namespace trustinfer::a5
