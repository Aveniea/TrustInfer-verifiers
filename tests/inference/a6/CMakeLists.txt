add_executable(test_a6_projection test_projection.c)
target_compile_features(test_a6_projection PRIVATE c_std_11)
target_include_directories(test_a6_projection PRIVATE "${PROJECT_SOURCE_DIR}/src/inference/a6")
if(UNIX)
    target_link_libraries(test_a6_projection PRIVATE m)
endif()

foreach(mode IN ITEMS clean mismatch skip threshold log_only branch_sampling)
    add_test(NAME inference.a6_projection_${mode}
        COMMAND "${CMAKE_COMMAND}" -DPROBE=$<TARGET_FILE:test_a6_projection>
            -DMODE=${mode} -P "${CMAKE_CURRENT_SOURCE_DIR}/check_projection.cmake")
endforeach()
