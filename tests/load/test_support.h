#pragma once

#include "../../src/common/alert.h"
#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

namespace fixture {

inline void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Require a load rejection to reach the caller as an exception.
// Returning normally would allow the loader to accept an invalid model.
template <typename Load>
void expect_load_rejection(Load load) {
    try {
        load();
    } catch (const trustinfer::load_rejected &) {
        return;
    }
    throw std::runtime_error("The model load continued after a violation");
}

inline void set_env(const char *key, const std::string &value) {
#ifdef _WIN32
    const int status = _putenv_s(key, value.c_str());
#else
    const int status = setenv(key, value.c_str(), 1);
#endif
    require(status == 0, "Could not configure the synthetic fixture");
}

// Isolate each set of reference files in a temporary directory.
class profile_dir {
  public:
    const std::filesystem::path path;

    profile_dir() : path("load-test-" + std::to_string(std::random_device{}())) {
        require(std::filesystem::create_directory(path),
                "Could not create a test profile directory");
    }

    profile_dir(const profile_dir &) = delete;
    profile_dir &operator=(const profile_dir &) = delete;

    ~profile_dir() {
        std::error_code ignored;
        for (const auto *name : {"index.txt", "weights.bin", "mapping.bin"}) {
            std::filesystem::remove(path / name, ignored);
        }
        std::filesystem::remove(path, ignored);
    }
};

} // namespace fixture
