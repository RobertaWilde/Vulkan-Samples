#!/usr/bin/env bash
# Build and run the pipeline layout compatibility tests + 1000-pipeline perf gate.
# Uses only the C++ standard library; no Vulkan device or headers are required.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BINARY="${BUILD_DIR}/plc_layout_compatibility_tests"

CXX="${CXX:-g++}"
CXX_STANDARD="${CXX_STANDARD:-17}"
WARNING_FLAGS="${WARNING_FLAGS:--Wall -Wextra -Wpedantic}"
OPTIMIZE_FLAGS="${OPTIMIZE_FLAGS:--O2}"

mkdir -p "${BUILD_DIR}"

echo "[run_tests] compiling with ${CXX} -std=c++${CXX_STANDARD} ${OPTIMIZE_FLAGS} ${WARNING_FLAGS}"
${CXX} -std="c++${CXX_STANDARD}" ${OPTIMIZE_FLAGS} ${WARNING_FLAGS} \
    -I"${REPO_ROOT}/framework" \
    "${SCRIPT_DIR}/test_pipeline_layout_compatibility.cpp" \
    "${REPO_ROOT}/framework/core/pipeline_layout_compatibility.cpp" \
    -o "${BINARY}"

echo "[run_tests] running ${BINARY} $*"
"${BINARY}" "$@"
