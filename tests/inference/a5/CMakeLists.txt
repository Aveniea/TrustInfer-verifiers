add_executable(test_a5_transfer test_transfer.cpp)
target_compile_features(test_a5_transfer PRIVATE cxx_std_17)
target_link_libraries(test_a5_transfer PRIVATE TrustInfer::verifiers)
if(MSVC)
    target_compile_definitions(test_a5_transfer PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
add_test(NAME inference.a5_transfer COMMAND test_a5_transfer)

add_test(NAME inference.a5_environment COMMAND test_a5_transfer --config)
set_tests_properties(inference.a5_environment PROPERTIES ENVIRONMENT
    "TRUSTINFER_A5_RUNTIME=1;TRUSTINFER_A5_DETECT=1;TRUSTINFER_A5_VERIFY_RATE=0.125;TRUSTINFER_A5_VERIFY_SEED=127")

if(TRUSTINFER_TEST_CUDA)
    add_executable(test_a5_device_copy test_device_copy.cu)
    target_link_libraries(test_a5_device_copy PRIVATE TrustInfer::verifiers)
    set_target_properties(test_a5_device_copy PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    add_test(NAME inference.a5_device_copy COMMAND test_a5_device_copy)
endif()
