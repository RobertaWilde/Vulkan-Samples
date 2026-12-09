#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${TMPDIR:-/tmp}/vkb-resolution-matrix-build-$$}"
CXX_COMPILER="${CXX:-g++}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_CXX_COMPILER="${CXX_COMPILER}"

cmake --build "${BUILD_DIR}" --parallel "$(nproc)"

"${BUILD_DIR}/vkb_resolution_matrix_check"
