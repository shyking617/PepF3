#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py=${P:-python}
cuda=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
inc=$("$py" -c 'from jax import ffi;print(ffi.include_dir())')
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$cuda/bin/nvcc" -ccbin /usr/bin/g++ -arch=sm_80 -std=c++17 -O3 -Xcompiler=-fPIC -Xptxas=-v -lineinfo -c kernels.cu -o "$tmp/k.o"
/usr/bin/g++ -std=c++17 -fPIC -shared -O3 -I"$inc" -I"$cuda/targets/x86_64-linux/include" -I"$cuda/include" ffi.cc "$tmp/k.o" -L"$cuda/lib" -L"$cuda/lib64" -lcudart -o "$tmp/pep3.so"
mv "$tmp/pep3.so" ./pep3.so
