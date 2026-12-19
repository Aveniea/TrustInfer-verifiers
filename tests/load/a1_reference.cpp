#include "test_support.h"

#include <array>
#include <cstdint>
#include <new>

#include "a1/a1_entries.inc"

using fixture::require;
using fixture::set_env;

static void start_load(bool enroll) {
    // Reset the checker state to simulate a new model load.
    a1_entry::st.~state();
    new (&a1_entry::st) a1_entry::state();
    set_env("TRUSTINFER_A1_CALIBRATE", enroll ? "1" : "0");
    set_env("TRUSTINFER_A1_DETECT", enroll ? "0" : "1");
}

int main() {
    const fixture::profile_dir profile;
    set_env("TRUSTINFER_A1_PROFILE_DIR", profile.path.string());
    set_env("TRUSTINFER_A1_MODEL_SHA256", std::string(64, 'a'));
    set_env("TRUSTINFER_A1_LAYERS", "1");
    set_env("TRUSTINFER_A1_FULL", "1");
    set_env("TRUSTINFER_A1_SAMPLE_K", "0");
    set_env("TRUSTINFER_A1_VERIFY_SEED", "42");

    std::array<uint16_t, 8> bits{0x3800, 0x3c00, 0xb800, 0xbc00, 0, 0, 0, 0};
    const auto check = [&] {
        trustinfer_a1_check_weight(0, bits.data(), bits.size(), 4, 2, "ffn-up");
    };
    start_load(true);
    check();
    std::filesystem::permissions(profile.path / "weights.bin", std::filesystem::perms::owner_read);

    start_load(false);
    check();
    require(a1_entry::st.checked == bits.size(), "Clean reference did not pass full comparison");

    start_load(false);
    bits[2] = 0x3800;
    fixture::expect_load_rejection(check);
    require(a1_entry::st.checked == 3, "Expected rejection at the third FP16 weight");
}
