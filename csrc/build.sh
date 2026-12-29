#!/usr/bin/env bash
# Reproducible 0-GPU build for Birdshot v4 Blackwell (sm_120 / sm_120a) persistent CUDA engines.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
OUT_DIR="${REPO_ROOT}/var"
mkdir -p "${OUT_DIR}"

echo "[build] compiling v4-ternary (sm_120) -> ${OUT_DIR}/libbirdshot_ternary.so"
"${NVCC}" -O3 -std=c++20 -gencode arch=compute_120,code=sm_120 --use_fast_math \
    --shared -Xcompiler -fPIC -Xptxas=-v \
    "${REPO_ROOT}/csrc/birdshot_ternary.cu" \
    -o "${OUT_DIR}/libbirdshot_ternary.so"

echo "[build] compiling v4-nvfp4 (sm_120a) -> ${OUT_DIR}/libbirdshot_nvfp4.so"
"${NVCC}" -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a --use_fast_math \
    --shared -Xcompiler -fPIC -Xptxas=-v \
    "${REPO_ROOT}/csrc/birdshot_nvfp4.cu" \
    -o "${OUT_DIR}/libbirdshot_nvfp4.so"

ls -lh "${OUT_DIR}/libbirdshot_ternary.so" "${OUT_DIR}/libbirdshot_nvfp4.so"
