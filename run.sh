#!/usr/bin/env bash
# One-shot: assemble the hand-written PTX for the local GPU arch, then run the
# kernel workbench.
#
# Only ptxas is required. There is no CUDA C, no C++, and no nvcc in this path.
# (nvcc ships ptxas, so a normal CUDA install is enough; set PTXAS= to override.)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ARCH="${1:-}"
if [ -z "$ARCH" ]; then
  ARCH=$(python3 tools/gpu_arch.py)
fi
if [ -z "${PTXAS:-}" ]; then
  PTXAS="$(command -v ptxas || echo /usr/local/cuda/bin/ptxas)"
fi
[ -x "$PTXAS" ] || { echo "ptxas not found; set PTXAS=" >&2; exit 1; }
echo "arch: $ARCH   ptxas: $PTXAS"
PTXAS="$PTXAS" bash tools/build_ptx.sh "$ARCH"
T4_CUBINS="$PWD/build" python3 tests/workbench.py
