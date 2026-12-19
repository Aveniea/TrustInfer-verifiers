add_executable(trustinfer_a4_cpu_test test_cpu_check.cpp)
target_compile_features(trustinfer_a4_cpu_test PRIVATE cxx_std_17)
target_include_directories(trustinfer_a4_cpu_test PRIVATE
    "${PROJECT_SOURCE_DIR}/src/inference/a4"
)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/a4-policy.txt"
    "TRUSTINFER_A4_TOLERANCE_V2 0.125 0.125 0.375 0.25")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/a4-cpu-policy.txt"
    "TRUSTINFER_A4_TOLERANCE_V1 0.125 0.125")
add_test(NAME a4_reject_incomplete_policy
    COMMAND trustinfer_a4_cpu_test --reject-incomplete-policy a4-cpu-policy.txt)
add_test(NAME a4_cpu_recomputation COMMAND trustinfer_a4_cpu_test)
add_test(NAME a4_policy_integrity COMMAND trustinfer_a4_cpu_test a4-policy.txt)

# Compilation alone does not require a GPU.
if(CMAKE_CUDA_COMPILER_LOADED)
    add_library(trustinfer_a4_cuda_compile OBJECT compile_gpu_check.cu)
    target_include_directories(trustinfer_a4_cuda_compile PRIVATE
        "${PROJECT_SOURCE_DIR}/src/inference/a4")
    set_target_properties(trustinfer_a4_cuda_compile PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
endif()

if(TRUSTINFER_TEST_CUDA)
    add_executable(trustinfer_a4_dual_test test_dual_check.cu)
    target_include_directories(trustinfer_a4_dual_test PRIVATE
        "${PROJECT_SOURCE_DIR}/src/inference/a4")
    set_target_properties(trustinfer_a4_dual_test PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    add_test(NAME inference.a4_dual_check COMMAND trustinfer_a4_dual_test a4-policy.txt)

    add_executable(trustinfer_a4_device_test test_gpu_check.cu)
    target_include_directories(trustinfer_a4_device_test PRIVATE
        "${PROJECT_SOURCE_DIR}/src/inference/a4")
    set_target_properties(trustinfer_a4_device_test PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    add_test(NAME inference.a4_gpu_warning COMMAND "${CMAKE_COMMAND}"
        "-DGPU=$<TARGET_FILE:trustinfer_a4_device_test>"
        -P "${PROJECT_SOURCE_DIR}/tests/check_alerts.cmake")
endif()
