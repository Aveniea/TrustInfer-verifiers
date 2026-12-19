#ifndef TRUSTINFER_SHA256_H
#define TRUSTINFER_SHA256_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(TRUSTINFER_USE_OPENSSL_SHA256)
#include <openssl/sha.h>
#endif

// Compute a SHA-256 digest over the supplied bytes.
namespace trustinfer_crypto {

class Sha256 {
  public:
    Sha256() : total_(0), buffered_(0) {
        state_[0] = 0x6a09e667U;
        state_[1] = 0xbb67ae85U;
        state_[2] = 0x3c6ef372U;
        state_[3] = 0xa54ff53aU;
        state_[4] = 0x510e527fU;
        state_[5] = 0x9b05688cU;
        state_[6] = 0x1f83d9abU;
        state_[7] = 0x5be0cd19U;
    }

    void update(const void *data, size_t length) {
        const uint8_t *input = static_cast<const uint8_t *>(data);
        total_ += static_cast<uint64_t>(length);
        while (length != 0) {
            const size_t space = 64 - buffered_;
            const size_t count = length < space ? length : space;
            std::memcpy(buffer_ + buffered_, input, count);
            buffered_ += count;
            input += count;
            length -= count;
            if (buffered_ == 64) {
                compress(buffer_);
                buffered_ = 0;
            }
        }
    }

    std::string hex_digest() {
        const uint64_t bits = total_ * 8;
        buffer_[buffered_++] = 0x80;
        if (buffered_ > 56) {
            while (buffered_ < 64)
                buffer_[buffered_++] = 0;
            compress(buffer_);
            buffered_ = 0;
        }
        while (buffered_ < 56)
            buffer_[buffered_++] = 0;
        for (int shift = 56; shift >= 0; shift -= 8) {
            buffer_[buffered_++] = static_cast<uint8_t>(bits >> shift);
        }
        compress(buffer_);

        static const char digits[] = "0123456789abcdef";
        std::string output;
        output.reserve(64);
        for (int word = 0; word < 8; ++word) {
            for (int shift = 24; shift >= 0; shift -= 8) {
                const uint8_t byte = static_cast<uint8_t>(state_[word] >> shift);
                output.push_back(digits[byte >> 4]);
                output.push_back(digits[byte & 15]);
            }
        }
        return output;
    }

  private:
    static uint32_t rotate_right(uint32_t value, unsigned amount) {
        return (value >> amount) | (value << (32 - amount));
    }

    static uint32_t load32(const uint8_t *data) {
        return (static_cast<uint32_t>(data[0]) << 24) | (static_cast<uint32_t>(data[1]) << 16) |
               (static_cast<uint32_t>(data[2]) << 8) | static_cast<uint32_t>(data[3]);
    }

    void compress(const uint8_t *block) {
        static const uint32_t k[64] = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
            0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
            0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
            0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
            0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
            0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
            0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
            0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = load32(block + i * 4);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 =
                rotate_right(w[i - 15], 7) ^ rotate_right(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 =
                rotate_right(w[i - 2], 17) ^ rotate_right(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            const uint32_t choose = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + choose + k[i] + w[i];
            const uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint8_t buffer_[64];
    uint64_t total_;
    size_t buffered_;
};

inline std::string sha256_hex(const void *data, size_t bytes) {
#if defined(TRUSTINFER_USE_OPENSSL_SHA256)
    unsigned char digest[SHA256_DIGEST_LENGTH];
    if (SHA256(static_cast<const unsigned char *>(data), bytes, digest) == nullptr) {
        return std::string();
    }
    static const char digits[] = "0123456789abcdef";
    std::string output;
    output.reserve(SHA256_DIGEST_LENGTH * 2);
    for (unsigned char byte : digest) {
        output.push_back(digits[byte >> 4]);
        output.push_back(digits[byte & 15]);
    }
    return output;
#else
    Sha256 hash;
    hash.update(data, bytes);
    return hash.hex_digest();
#endif
}

} // namespace trustinfer_crypto

#endif
