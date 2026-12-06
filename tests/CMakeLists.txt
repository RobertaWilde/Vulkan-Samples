# Copyright (c) 2026, Arm Limited and Contributors
#
# SPDX-License-Identifier: Apache-2.0

add_executable(material_variant_cache_test
    material_variant_cache_test.cpp
    ../framework/common/material_variant_cache.cpp)

target_include_directories(material_variant_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../framework)
target_compile_features(material_variant_cache_test PRIVATE cxx_std_20)

add_test(NAME material_variant_cache_test COMMAND material_variant_cache_test)
