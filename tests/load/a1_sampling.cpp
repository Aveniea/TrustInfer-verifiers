#include "a1/a1_sample.h"
#include "test_support.h"

#include <algorithm>
#include <set>
#include <vector>

using fixture::require;

static std::vector<uint32_t> sample(uint32_t k) {
    constexpr uint32_t n = 512;
    std::vector<uint32_t> indices;
    uint64_t checked = 0;
    const bool matched = a1_entry::compare(n, k, 42, checked, [&](uint32_t at) {
        require(at < n, "Index outside the tensor");
        indices.push_back(at);
        return true;
    });
    require(matched && checked == k && indices.size() == k, "Incorrect comparison count");
    require(std::set<uint32_t>(indices.begin(), indices.end()).size() == k,
            "A weight was sampled twice");
    return indices;
}

int main() {
    require(sample(0).empty(), "A zero budget must skip all comparisons");
    const auto small = sample(32);
    const auto large = sample(256);
    require(std::equal(small.begin(), small.end(), large.begin()), "Seeded sample prefix changed");

    uint64_t checked = 0;
    const bool matched =
        a1_entry::compare(512, 256, 42, checked, [&](uint32_t at) { return at != large[3]; });
    require(!matched && checked == 4, "Expected early termination on the fourth sampled weight");
    bool rejected = false;
    try {
        sample(513);
    } catch (const std::runtime_error &e) {
        rejected = std::string(e.what()) == "A1 sample exceeds tensor size";
    }
    require(rejected, "An oversized budget must be rejected");
}
