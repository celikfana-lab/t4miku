#!/usr/bin/env bash
# Compile every c/*.c to build/c_ref/ via clang device-only + ptxas.
# This is the portability reference. The shipped kernels are ptx/*.ptx,
# assembled by tools/build_ptx.sh -- see README.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/tools/env.sh"
mkdir -p "$ROOT/build/c_ref"
ok=0
for f in "$ROOT"/c/*.c; do
  [ -e "$f" ] || continue
  name=$(basename "$f" .c)
  echo "== $name"
  "$CLANGXX" -x cuda --cuda-path="$NVROOT" \
      -I"$CUDART" -I"$CURAND" -I"$CCCL" \
      --cuda-gpu-arch="$ARCH" --cuda-device-only -O3 -S \
      -o "$ROOT/build/c_ref/$name.ptx" "$f"
  "$PTXAS" -arch="$ARCH" -v "$ROOT/build/c_ref/$name.ptx" -o "$ROOT/build/c_ref/$name.cubin" 2>&1 \
      | sed -E 's/^/   /'
  ok=$((ok+1))
done
echo "built $ok kernel file(s)"
