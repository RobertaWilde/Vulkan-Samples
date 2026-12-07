#!/usr/bin/env bash
# Canonical verification entry point for the pipeline layout compatibility feature.
# Builds the headless check + 1000-pipeline/50ms performance gate with CMake and
# runs it. The core module is STL-only, so no Vulkan SDK, headers, device or
# submodules are required.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-/tmp/vkb-pipeline-layout-compat-build-$$}"
CXX_COMPILER="${CXX:-g++}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${CXX_COMPILER}"

cmake --build "${BUILD_DIR}" --parallel "$(nproc)"

"${BUILD_DIR}/plc_layout_compatibility_tests" "$@"
