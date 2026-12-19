function(add_load_test name)
    add_executable(${name} ${name}.cpp)
    target_compile_features(${name} PRIVATE cxx_std_17)
    target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/src/load")
    add_test(NAME load.${name} COMMAND ${name})
endfunction()

add_load_test(a1_sampling)
if(UNIX)
    # The weight loader uses POSIX file mapping and permission checks.
    add_load_test(a1_reference)
endif()
add_load_test(a2_mapping)
add_load_test(a3_placement)
