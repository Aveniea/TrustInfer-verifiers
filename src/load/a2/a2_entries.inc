// Validate neuron ownership flags and the ordered GPU index list.
#include "a2_sampling.h"
#include "../../common/alert.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <fstream>
#include <utility>
#include "entry_state.inc"

static bool trustinfer_a2_validate_gpu_split(const int32_t *flags, size_t flag_count,
                                             const int32_t *ids, size_t id_count,
                                             int64_t expected_neurons, int64_t *gpu_neurons_out,
                                             bool check_membership) {
    if (!gpu_neurons_out || !flags || expected_neurons <= 0 || expected_neurons > a2_max_width ||
        flag_count != static_cast<size_t>(expected_neurons)) {
        return false;
    }

    int64_t gpu_neurons = 0;
    for (size_t i = 0; i < flag_count; ++i) {
        if (flags[i] != 0 && flags[i] != 1) {
            return false;
        }
        gpu_neurons += flags[i];
    }

    if (!ids) {
        // Only layers assigned to a single device can omit the index list.
        if (id_count != 0 || (gpu_neurons != 0 && gpu_neurons != expected_neurons)) {
            return false;
        }

        *gpu_neurons_out = gpu_neurons;
        return true;
    }

    if (id_count != static_cast<size_t>(gpu_neurons)) {
        return false;
    }

    int32_t previous = -1;
    for (size_t i = 0; i < id_count; ++i) {
        const int32_t neuron = ids[i];
        if (neuron < 0 || neuron >= expected_neurons || neuron <= previous ||
            (check_membership && flags[neuron] != 1)) {
            return false;
        }

        previous = neuron;
    }

    *gpu_neurons_out = gpu_neurons;
    return true;
}

#include "entry_profile.inc"
