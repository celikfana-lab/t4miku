#!/usr/bin/env bash
# Assemble the hand-written PTX kernels. ptxas ONLY -- no nvcc, no clang,
# no CUDA C. This is the shipped path.
#
# The .target line in each .ptx is rewritten to $ARCH so the same source can be
# retargeted (the kernels use sm_75-era tensor core ops, which are a strict
# subset of sm_80+; the T4 is the design target).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${1:-${ARCH:-sm_75}}"
PTXAS="${PTXAS:-$(command -v ptxas || true)}"
[ -n "$PTXAS" ] || { echo "ptxas not found; set PTXAS=" >&2; exit 1; }

mkdir -p "$ROOT/build"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

ok=0
for f in "$ROOT"/ptx/*.ptx; do
  [ -e "$f" ] || continue
  name=$(basename "$f" .ptx)
  echo "== $name (raw PTX)"
  sed "s/^\.target .*/.target $ARCH/" "$f" > "$tmp/$name.ptx"
  "$PTXAS" -arch="$ARCH" -O3 "$tmp/$name.ptx" \
      -o "$ROOT/build/$name.cubin" 2>&1 | sed -E 's/^/   /'
  ok=$((ok+1))
done
echo "assembled $ok hand-written PTX kernel(s) for $ARCH"
