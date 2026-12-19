#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_fp16.h>
#include "cpu_fixture.h"

struct device_buffers {
    half weight;
    float input, predictor[2], result[2];
    int64_t slot;
    unsigned long long count, stats[6];
};

static device_buffers *device;
static a4_gpu_config gpu_policy;

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

static bool bind_gpu(const a4_gpu_config &config) {
    gpu_policy = config;
    return device && config.rate == 1.0 && config.atol == 0.375f && config.rtol == 0.25f &&
           trustinfer_a4_reset_gpu_stats(device->stats, nullptr) == cudaSuccess;
}

// All steps share a request. Compare cumulative alarm counts after both branches finish.
static bool run_step(int step, float cpu_value, float gpu_value, int cpu_alarms,
                     unsigned long long gpu_alarms) {
    const a4_layer layer{0, "layer/0/up"};
    const uint16_t weight = 0x4000, input = 0x3c00;
    float observed = cpu_value;
    if (!cpu_begin(layer, step)) {
        return false;
    }
    cpu_check(1, 0, 1, &weight, &input, &observed);

    check_cuda(cudaMemcpy(device->result, &gpu_value, sizeof(gpu_value), cudaMemcpyHostToDevice));
    check_cuda(trustinfer_a4_check_sparse_results(
        &device->weight, &device->input, device->result, device->predictor, nullptr, 1, 2, 1, 1,
        layer, step, 0.5f, gpu_policy, &device->slot, &device->count, device->stats, nullptr));
    check_cuda(cudaDeviceSynchronize());
    device_buffers host{};
    check_cuda(cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost));

    if (a4_verified_count.load() != step || host.count != 1 ||
        host.stats[1] != static_cast<unsigned long long>(step) ||
        a4_detected_count.load() != cpu_alarms || host.stats[2] != gpu_alarms ||
        observed != cpu_value || host.result[0] != gpu_value) {
        std::fprintf(stderr, "Unexpected A4 state at step %d: CPU alarms=%d GPU alarms=%llu\n",
                     step, a4_detected_count.load(), host.stats[2]);
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    constexpr auto digest = "1abcd43686fc52437d6fd5c1f1138fd9140482f0559282ab35748c240825fec5";
    if (argc != 2 || !trustinfer_a4_load_policy(argv[1], digest))
        return EXIT_FAILURE;

    device_buffers initial{};
    initial.stats[2] = 1;
    initial.weight = __float2half(2.0f);
    initial.input = 1.0f;
    initial.predictor[0] = 1.0f;
    check_cuda(cudaMalloc(&device, sizeof(initial)));
    check_cuda(cudaMemcpy(device, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    a4_verify_rate = 1.0;

    // Check both branches at every step, including when only one result exceeds tolerance.
    const bool ok = trustinfer_a4_begin_case(bind_cpu, bind_gpu) && cpu_begin && cpu_check &&
                    run_step(1, 2.0f, 2.0f, 0, 0) && run_step(2, 2.375f, 2.875f, 0, 0) &&
                    run_step(3, 2.5f, 2.5f, 1, 0) && run_step(4, 2.0f, 3.0f, 1, 1) &&
                    run_step(5, 3.0f, 3.0f, 2, 2) && run_step(6, 2.0f, 2.0f, 2, 2);
    check_cuda(cudaFree(device));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
