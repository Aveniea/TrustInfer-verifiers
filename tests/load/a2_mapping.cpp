#include "test_support.h"

#include <cstdint>
#include <iterator>

#include "a2/a2_entries.inc"

using fixture::require;
using fixture::set_env;

int main() {
    const fixture::profile_dir profile;
    set_env("TRUSTINFER_A2_BASELINE", (profile.path / "mapping.bin").string());
    set_env("TRUSTINFER_A2_MODEL_SHA256", std::string(64, 'a'));
    set_env("TRUSTINFER_A2_ADAPTER_SHA256", std::string(64, 'b'));
    set_env("TRUSTINFER_A2_VERIFY_SEED", "42");

    int32_t flags[] = {0, 1, 0, 1, 0, 1, 0, 1};
    int32_t ids[] = {1, 3, 5, 7};
    const auto verify = [&](bool enrolling = false) {
        return a2_verify_entries(0, flags, std::size(flags), ids, std::size(ids), 8, 1, enrolling);
    };
    int64_t gpu = 0;
    const auto valid = [&](size_t nflags, const int32_t *list, size_t count) {
        return trustinfer_a2_validate_gpu_split(flags, nflags, list, count, 8, &gpu, true);
    };
    require(!valid(7, ids, 4), "A short ownership mask must be rejected");
    require(!valid(8, ids, 3), "A short GPU index list must be rejected");
    require(!valid(8, nullptr, 0), "A split layer requires the GPU index list");
    require(!valid(8, nullptr, 4), "A missing GPU index list cannot have a positive length");
    const int32_t single[] = {1, 1};
    require(trustinfer_a2_validate_gpu_split(single, 2, nullptr, 0, 2, &gpu, true) && gpu == 2,
            "A single-device layer may omit the GPU index list");
    ids[1] = 4;
    require(!valid(8, ids, 4), "Enrollment requires GPU IDs to agree with ownership");
    ids[1] = 3;
    require(verify(true) == 0, "Could not enroll the trusted mapping");

    // Check that the sample count rounds up separately for each table.
    set_env("TRUSTINFER_A2_VERIFY_BP", "10");
    require(verify() == 0 && a2_checked_entries == 2, "Expected one check per table");

    set_env("TRUSTINFER_A2_VERIFY_BP", "10000");
    require(verify() == 0 && a2_checked_entries == 12, "Full mapping comparison failed");
    std::swap(flags[3], flags[4]);
    fixture::expect_load_rejection(verify);
    require(a2_detected_count == 1 && a2_checked_entries == 4,
            "Expected rejection at the first inconsistent ownership flag");
    std::swap(flags[3], flags[4]);
    ids[1] = 4;
    fixture::expect_load_rejection(verify);
    require(a2_detected_count == 1 && a2_checked_entries == 10,
            "Expected rejection at the second GPU index");
    ids[1] = ids[0];
    fixture::expect_load_rejection(verify);
    require(a2_detected_count == 0 && a2_checked_entries == 0,
            "Duplicate indices should fail the structural guard");

    ids[1] = 3;
    set_env("TRUSTINFER_A2_MODEL_SHA256", std::string(64, 'c'));
    fixture::expect_load_rejection(verify);
    require(a2_detected_count == 0 && a2_checked_entries == 0,
            "A different model identity must fail before comparison");
}
