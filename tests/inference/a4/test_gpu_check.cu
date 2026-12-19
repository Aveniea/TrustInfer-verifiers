// Check device warnings and verify that the observed result is preserved.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "check.inc"

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA fixture failed: %s\n", cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

struct buffers {
    half weight;
    float input, result, predictor;
    int64_t slot;
    unsigned long long count, stats[6];
};

static bool run(buffers *device, float observed, bool enabled, unsigned long long expected_alarms) {
    buffers host{};
    host.weight = __float2half(2.0f);
    host.input = 1.0f;
    host.result = observed;
    host.predictor = 1.0f;
    check(cudaMemcpy(device, &host, sizeof(host), cudaMemcpyHostToDevice));

    trustinfer_a4_select_sparse_results<<<1, 32>>>(
        &device->predictor, nullptr, 1, 1, 1, 123, 0, 1.0, 0.5f, &device->slot,
        &device->count, device->stats);
    check(cudaGetLastError());
    trustinfer_a4_verify_sparse_results<<<1, 32>>>(
        &device->weight, &device->input, &device->result, nullptr, &device->slot,
        &device->count, 1, 1, 1, 0.25f, 0.0f, enabled, device->stats);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost));
    return host.count == 1 && host.stats[1] == 1 && host.stats[2] == expected_alarms &&
           host.result == observed;
}

int main() {
    buffers *device = nullptr;
    check(cudaMalloc(&device, sizeof(buffers)));
    // A disabled alarm and the exact tolerance boundary are silent. After a
    // mismatch, a clean launch on the same device must still succeed.
    const bool ok = run(device, 3.0f, false, 0) && run(device, 2.25f, true, 0) &&
                    run(device, 3.0f, true, 1) && run(device, 2.0f, true, 0);
    check(cudaFree(device));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
