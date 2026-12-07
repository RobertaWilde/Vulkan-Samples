# Standalone build for the pipeline layout compatibility tests and performance gate.
# This project has no Vulkan dependency; it compiles the pure C++ core module and
# the self-contained test runner.
#
#   cmake -S tests/pipeline_layout_compatibility -B build-plc-tests
#   cmake --build build-plc-tests
#   ctest --test-dir build-plc-tests --output-on-failure

cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(pipeline_layout_compatibility_tests LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

add_executable(plc_layout_compatibility_tests
    test_pipeline_layout_compatibility.cpp
    ../../framework/core/pipeline_layout_compatibility.cpp
)

target_include_directories(plc_layout_compatibility_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../framework
)

if(MSVC)
    target_compile_options(plc_layout_compatibility_tests PRIVATE /W4 /WX)
else()
    target_compile_options(plc_layout_compatibility_tests PRIVATE
        -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers)
endif()

enable_testing()
add_test(NAME pipeline_layout_compatibility
         COMMAND plc_layout_compatibility_tests)
add_test(NAME pipeline_layout_compatibility_perf
         COMMAND plc_layout_compatibility_tests --bench)
