#!/usr/bin/env bash
set -euo pipefail

# Portable C++20 builder for external/DeepStruggle (`ts_engine` nanobind extension).
# - On Linux (CUDA training clusters): uses clang++ + ThinLTO + libgomp.so.1 (shared with PyTorch).
# - On macOS (local dev & tests): uses Apple Clang + std::thread fallback (-DTS_LTO=OFF).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DS_DIR="${ROOT_DIR}/external/DeepStruggle"
BUILD_DIR="${TS_ENGINE_BUILD_DIR:-${DS_DIR}/build/release}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.venv/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

if [[ -d "${ROOT_DIR}/.venv/bin" ]]; then
    export PATH="${ROOT_DIR}/.venv/bin:${PATH}"
fi

SET_STATE_PATCH="${ROOT_DIR}/patches/deepstruggle_set_state_refresh.patch"
if [[ -f "${SET_STATE_PATCH}" ]] && git -C "${DS_DIR}" apply --check "${SET_STATE_PATCH}" >/dev/null 2>&1; then
    echo "[build_engine] Applying set_state refresh patch..."
    git -C "${DS_DIR}" apply "${SET_STATE_PATCH}"
fi

OS_NAME="$(uname -s)"
EXTRA_CMAKE_ARGS=()
if [[ "${OS_NAME}" == "Darwin" ]]; then
    PATCH_FILE="${ROOT_DIR}/patches/deepstruggle_macos.patch"
    if [[ -f "${PATCH_FILE}" ]] && git -C "${DS_DIR}" apply --check "${PATCH_FILE}" >/dev/null 2>&1; then
        echo "[build_engine] Applying macOS OpenMP fallback patch..."
        git -C "${DS_DIR}" apply "${PATCH_FILE}"
    fi
    EXTRA_CMAKE_ARGS+=(-DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DTS_LTO=OFF)
    NPROC="$(sysctl -n hw.ncpu)"
else
    NPROC="$(nproc)"
fi

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=(-G Ninja)
fi

echo "[build_engine] OS=${OS_NAME} Python=${PYTHON_BIN} Build=${BUILD_DIR} Jobs=${NPROC}"
cmake "${GEN_ARGS[@]}" -B "${BUILD_DIR}" -S "${DS_DIR}" \
    -DPython_EXECUTABLE="${PYTHON_BIN}" \
    "${EXTRA_CMAKE_ARGS[@]}"

cmake --build "${BUILD_DIR}" -j "${NPROC}" --target ts_engine
echo "[build_engine] Done: $(ls "${BUILD_DIR}"/ts_engine*)"
