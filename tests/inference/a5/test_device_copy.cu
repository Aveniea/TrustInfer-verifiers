#include "inference/a5/transfer_hook.inc"
#include <cuda_runtime.h>
#include <array>

// Use a real device allocation and stream with the generic copy interface.
static bool verify_device_copy(void *device, cudaStream_t stream) {
    using namespace trustinfer::a5;
    const std::array<uint8_t, 6> source = {1, 2, 0, 3, 4, 0};
    const copy_view view{source.data(), source.size(), 2, 2, 3, "rows"};
    trustinfer_a5_infer_state state;
    state.runtime = true;
    state.detect = true;
    state.verify_rate = 1.0;
    auto upload = [&](const void *src, size_t bytes) {
        return cudaMemcpyAsync(device, src, bytes, cudaMemcpyHostToDevice, stream);
    };
    auto readback = [&](void *dst, size_t bytes) {
        return cudaMemcpyAsync(dst, device, bytes, cudaMemcpyDeviceToHost, stream);
    };
    auto sync = [&]() { return cudaStreamSynchronize(stream); };
    auto checked = check_copy(view, upload, readback, sync, state);
    if (checked.outcome != status::checked || checked.mismatch || state.checked != 1)
        return false;

    std::array<uint8_t, 4> actual{};
    const std::array<uint8_t, 4> expected = {1, 2, 3, 4};
    return readback(actual.data(), actual.size()) == cudaSuccess && sync() == cudaSuccess &&
           actual == expected;
}

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess)
        return EXIT_FAILURE;
    void *device = nullptr;
    bool ok = cudaMalloc(&device, 4) == cudaSuccess && verify_device_copy(device, stream);
    if (device && cudaFree(device) != cudaSuccess)
        ok = false;
    if (cudaStreamDestroy(stream) != cudaSuccess)
        ok = false;
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
