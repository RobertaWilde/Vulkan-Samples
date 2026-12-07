cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	project(vkb_barrier_planner_check LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(vkb_barrier_planner_check
	barrier_planner_check.cpp
	../../framework/common/barrier_planner.cpp)

target_include_directories(vkb_barrier_planner_check PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/../../framework/common
	${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/vulkan/include)

if(NOT MSVC)
	target_compile_options(vkb_barrier_planner_check PRIVATE
		-Wall
		-Wextra
		-Wpedantic
		-Werror
		-Wno-missing-field-initializers)
endif()

enable_testing()
add_test(NAME barrier_planner_check COMMAND vkb_barrier_planner_check)
