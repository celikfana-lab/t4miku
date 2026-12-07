#!/usr/bin/env bash
# Compile c/*.c -> build/*.cubin with nvcc (any CUDA box, any arch).
# usage: tools/build_nvcc.sh [sm_75|sm_80|sm_86|...]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${1:-sm_75}"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
mkdir -p "$ROOT/build/c_ref"
for f in "$ROOT"/c/*.c; do
  [ -e "$f" ] || continue
  name=$(basename "$f" .c)
  echo "== $name ($ARCH)"
  "$NVCC" -cubin -arch="$ARCH" -O3 --use_fast_math -o "$ROOT/build/c_ref/$name.cubin" "$f"
done
echo "built -> $ROOT/build"
