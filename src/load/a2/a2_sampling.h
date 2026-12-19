#pragma once

#include <cstdint>
#include <limits>

namespace a2_sampling {

inline bool parse_u32(const char *text, uint32_t &out) {
    if (text == nullptr || *text == '\0') {
        return false;
    }
    uint32_t value = 0;
    for (; *text != '\0'; ++text) {
        if (*text < '0' || *text > '9') {
            return false;
        }
        const uint32_t digit = static_cast<uint32_t>(*text - '0');
        if (value > (std::numeric_limits<uint32_t>::max() - digit) / 10u) {
            return false;
        }
        value = value * 10u + digit;
    }
    out = value;
    return true;
}

} // namespace a2_sampling
