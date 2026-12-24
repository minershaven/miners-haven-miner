#!/usr/bin/env bash
# Builds kernels/neb_table.ptx from kernels/neb_table.cu (the NEB project's table and combine kernels) as PTX text,
# which the miner hands to the NVIDIA driver at run time. clang is enough; see tools/exccgpu/build.sh for CUDA_TK.
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_TK:?set CUDA_TK to the toolkit folder (see tools/exccgpu/build.sh)}"
clang++ -x cuda --cuda-path="$CUDA_TK" --cuda-gpu-arch=sm_75 --cuda-device-only -O3 -std=c++17 \
    -S -o ../../kernels/neb_table.ptx ../../kernels/neb_table.cu
grep '^\.visible \.entry' ../../kernels/neb_table.ptx
clang++ -x cuda --cuda-path="$CUDA_TK" --cuda-gpu-arch=sm_75 --cuda-device-only -O3 -std=c++17 \
    -S -o ../../kernels/neb_fast.ptx ../../kernels/neb_fast.cu
grep '^\.visible \.entry' ../../kernels/neb_fast.ptx
