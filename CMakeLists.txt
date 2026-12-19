cmake_minimum_required(VERSION 3.20)
project(TrustInfer LANGUAGES C CXX)

add_library(trustinfer INTERFACE)
add_library(TrustInfer::verifiers ALIAS trustinfer)
target_include_directories(trustinfer INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(trustinfer INTERFACE c_std_11 cxx_std_17)

# Consumers can use the detector headers without building the test suite.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    return()
endif()

# Enable CUDA for device compilation or execution.
option(TRUSTINFER_COMPILE_CUDA "Compile the A4 CUDA kernels without launching them" OFF)
option(TRUSTINFER_TEST_CUDA "Run device tests for A4 and A5 with CUDA" OFF)
if(TRUSTINFER_COMPILE_CUDA OR TRUSTINFER_TEST_CUDA)
    enable_language(CUDA)
endif()

include(CTest)
if(BUILD_TESTING)
    # Keep test assertions active in optimized builds.
    if(MSVC)
        add_compile_options(/UNDEBUG /utf-8)
    else()
        add_compile_options(-UNDEBUG)
    endif()

    add_subdirectory(tests/load)
    add_subdirectory(tests/inference/a4)
    add_subdirectory(tests/inference/a5)
    add_subdirectory(tests/inference/a6)

    if(UNIX)
        set(a1_probe "-DA1=$<TARGET_FILE:a1_reference>")
    endif()
    add_test(NAME alerts.policy COMMAND "${CMAKE_COMMAND}"
        ${a1_probe} "-DA2=$<TARGET_FILE:a2_mapping>" "-DA3=$<TARGET_FILE:a3_placement>"
        "-DA4=$<TARGET_FILE:trustinfer_a4_cpu_test>" "-DA5=$<TARGET_FILE:test_a5_transfer>"
        "-DA6=$<TARGET_FILE:test_a6_projection>" -P "${PROJECT_SOURCE_DIR}/tests/check_alerts.cmake")
endif()

#[[
The following terms apply only to portions derived from the original runtime.

MIT License

Copyright (c) 2023 Georgi Gerganov
Copyright (c) 2023 SJTU-IPADS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
]]
