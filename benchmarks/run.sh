#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" JAX_DEFAULT_MATMUL_PRECISION=highest OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${PEPF3_BENCH_FLAGS:---xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false}"
gpu=$1
shift
if [[ "$gpu" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
else
    [[ "$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)" == NVIDIA\ A100-SXM4-80GB ]]
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    mkdir -p runs; exec 9>"runs/$uuid.lock"
    flock -n 9
    test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)"
    export CUDA_VISIBLE_DEVICES=$uuid JAX_PLATFORMS=cuda,cpu
fi
mkdir -p runs
out=$(mktemp -d "$PWD/runs/ef-XXXXXXXX")
echo "$out"
export OUT=$out XDG_CACHE_HOME=$out/cache CUDA_CACHE_PATH=$out/cuda JAX_COMPILATION_CACHE_DIR=$out/jax
printf '%q ' "$CUDA_VISIBLE_DEVICES" "$@" > "$out/command"
"${P:-python}" -u "$@" 2>&1 | tee "$out/log"
