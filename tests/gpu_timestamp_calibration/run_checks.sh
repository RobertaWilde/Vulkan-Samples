#!/usr/bin/env bash
# Build and run the GPU timestamp calibration acceptance checks.
# The core check is device-free (synthetic query results) and enforces the
# 64-queries/frame <= 0.1 ms settlement budget plus every required boundary.
# An optional real-Vulkan smoke binary is built/run when Vulkan is available.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-/tmp/vkb-gpu-timestamp-calibration-build-$$}"
CXX_COMPILER="${CXX:-g++}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_CXX_COMPILER="${CXX_COMPILER}"

cmake --build "${BUILD_DIR}" --parallel "$(nproc)"

"${BUILD_DIR}/vkb_gpu_timestamp_calibration_check"

if [[ -x "${BUILD_DIR}/vkb_gpu_timestamp_vulkan_smoke" ]]; then
	echo "== running optional Vulkan timestamp smoke test =="
	"${BUILD_DIR}/vkb_gpu_timestamp_vulkan_smoke"
fi
