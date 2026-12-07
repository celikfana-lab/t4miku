#!/usr/bin/env bash
# Compile every kernels/*.cu to sm_75 cubin via clang device-only + ptxas.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/tools/env.sh"
mkdir -p "$ROOT/build"
ok=0
for f in "$ROOT"/kernels/*.cu; do
  [ -e "$f" ] || continue
  name=$(basename "$f" .cu)
  echo "== $name"
  "$CLANGXX" -x cuda --cuda-path="$NVROOT" \
      -I"$CUDART" -I"$CURAND" -I"$CCCL" \
      --cuda-gpu-arch="$ARCH" --cuda-device-only -O3 -S \
      -o "$ROOT/build/$name.ptx" "$f"
  "$PTXAS" -arch="$ARCH" -v "$ROOT/build/$name.ptx" -o "$ROOT/build/$name.cubin" 2>&1 \
      | sed -E 's/^/   /'
  ok=$((ok+1))
done
echo "built $ok kernel file(s)"
