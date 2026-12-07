cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	project(vkb_gpu_timestamp_calibration_check LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(vkb_gpu_timestamp_calibration_check
	gpu_timestamp_calibration_check.cpp
	../../framework/common/gpu_timestamp_calibrator.cpp)

target_include_directories(vkb_gpu_timestamp_calibration_check PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/../../framework/common)

if(NOT MSVC)
	target_compile_options(vkb_gpu_timestamp_calibration_check PRIVATE
		-Wall
		-Wextra
		-Wpedantic
		-Werror
		-Wno-missing-field-initializers)
endif()

enable_testing()
add_test(NAME gpu_timestamp_calibration_check COMMAND vkb_gpu_timestamp_calibration_check)

# Optional real-Vulkan smoke test. The core checks are device-free and only need
# the C++ standard library; the smoke target is added when Vulkan headers and the
# loader are available (e.g. a Vulkan SDK or the populated third_party/vulkan).
find_path(VULKAN_INCLUDE_DIR
	NAMES vulkan/vulkan.h
	HINTS
		${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/vulkan/include
		$ENV{VULKAN_SDK}/Include)

find_library(VULKAN_LOADER_LIBRARY
	NAMES vulkan vulkan-1
	HINTS
		$ENV{VULKAN_SDK}/Lib
		$ENV{VULKAN_SDK}/lib)

if(VULKAN_INCLUDE_DIR AND VULKAN_LOADER_LIBRARY)
	add_executable(vkb_gpu_timestamp_vulkan_smoke
		gpu_timestamp_vulkan_smoke.cpp
		../../framework/common/gpu_timestamp_calibrator.cpp)

	target_include_directories(vkb_gpu_timestamp_vulkan_smoke PRIVATE
		${CMAKE_CURRENT_SOURCE_DIR}/../../framework/common
		${VULKAN_INCLUDE_DIR})

	target_link_libraries(vkb_gpu_timestamp_vulkan_smoke PRIVATE ${VULKAN_LOADER_LIBRARY})

	if(NOT MSVC)
		target_compile_options(vkb_gpu_timestamp_vulkan_smoke PRIVATE
			-Wall
			-Wextra
			-Wpedantic
			-Werror
			-Wno-missing-field-initializers)
	endif()

	add_test(NAME gpu_timestamp_vulkan_smoke COMMAND vkb_gpu_timestamp_vulkan_smoke)
	message(STATUS "Building optional Vulkan timestamp smoke test")
else()
	message(STATUS "Vulkan headers/loader not found; skipping the optional Vulkan smoke test "
	                "(device-free calibration checks still run)")
endif()
