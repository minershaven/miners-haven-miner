#!/usr/bin/env bash
# Builds kernels/eq1927.ptx, the Equihash (192,7) solver (Ycash), from kernels/eq1927.cu with clang.
# CUDA_TK is the toolkit folder that tools/exccgpu/build.sh describes.
set -euo pipefail
cd "$(dirname "$0")/../../kernels"
: "${CUDA_TK:?set CUDA_TK to the toolkit folder (see tools/exccgpu/build.sh)}"
clang++ -x cuda --cuda-path="$CUDA_TK" --cuda-gpu-arch=sm_75 --cuda-device-only -O3 -std=c++17 -S -o eq1927.ptx eq1927.cu
grep -c '^\.visible \.entry' eq1927.ptx
