#pragma once
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace a1_entry {
inline uint32_t number(const char *s) {
    if (!s || !*s)
        throw std::runtime_error("missing A1 integer option");
    uint32_t v = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9' || v > (UINT32_MAX - uint32_t(*s - '0')) / 10)
            throw std::runtime_error("invalid A1 integer option");
        v = v * 10 + uint32_t(*s - '0');
    }
    return v;
}

// Draw weight indices without replacement using a partial Fisher-Yates shuffle.
// Store only the swaps needed for the remaining draws.
struct sampler {
    std::mt19937 rng;
    std::unordered_map<uint32_t, uint32_t> swaps;

    explicit sampler(uint32_t seed) : rng(seed) {}

    uint32_t get(uint32_t i) const {
        auto it = swaps.find(i);
        return it == swaps.end() ? i : it->second;
    }

    uint32_t draw(uint32_t i, uint32_t n) {
        const uint32_t bound = n - i;
        if (!bound)
            throw std::runtime_error("A1 sampler exhausted");
        const uint32_t threshold = (uint32_t(0) - bound) % bound;
        uint32_t r;
        do {
            r = static_cast<uint32_t>(rng());
        } while (r < threshold);
        const uint32_t j = i + r % bound, value = get(j), replacement = get(i);
        if (j != i)
            swaps[j] = replacement;
        swaps.erase(i);
        return value;
    }
};

template <class Match>
bool compare(uint32_t n, uint32_t k, uint32_t seed, uint64_t &checked, Match matches) {
    if (k > n)
        throw std::runtime_error("A1 sample exceeds tensor size");
    if (k == n) {
        for (uint32_t i = 0; i < n; ++i) {
            ++checked;
            if (!matches(i))
                return false;
        }
    } else if (k) {
        sampler select(seed);
        for (uint32_t i = 0; i < k; ++i) {
            ++checked;
            if (!matches(select.draw(i, n)))
                return false;
        }
    }
    return true;
}
}
