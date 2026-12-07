#!/usr/bin/env bash
# One-shot: build for the local GPU arch and run the kernel workbench.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ARCH="${1:-}"
if [ -z "$ARCH" ]; then
  ARCH=$(python3 tools/gpu_arch.py)
fi
echo "arch: $ARCH"
NVCC="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)" bash tools/build_nvcc.sh "$ARCH"
T4_CUBINS="$PWD/build" python3 tests/workbench.py
