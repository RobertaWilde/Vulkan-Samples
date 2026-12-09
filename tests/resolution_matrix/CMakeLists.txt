# Copyright (c) 2026, Arm Limited and Contributors
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 the "License";
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	project(vkb_resolution_matrix_check LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(vkb_resolution_matrix_check resolution_matrix_check.cpp)

target_include_directories(vkb_resolution_matrix_check PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/../../framework/common)

if(NOT MSVC)
	target_compile_options(vkb_resolution_matrix_check PRIVATE
		-Wall
		-Wextra
		-Wpedantic
		-Werror
		-Wno-missing-field-initializers)
endif()

enable_testing()
add_test(NAME resolution_matrix_check COMMAND vkb_resolution_matrix_check)
