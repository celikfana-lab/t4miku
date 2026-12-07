#!/usr/bin/env bash
# Push a Kaggle kernel, poll it to completion, download its output.
# usage: scripts/kaggle_run.sh <kernel-dir> [timeout-minutes]
set -uo pipefail
DIR=$(cd "$1" && pwd)
MAX=${2:-45}
REF=$(python3 - "$DIR/kernel-metadata.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))["id"])
PY
)
echo "== kernel: $REF  dir: $DIR"
if ! kaggle kernels push -p "$DIR" 2>&1 | tee /tmp/kgl_push.log; then
  echo "PUSH FAILED"; exit 1
fi
start=$(date +%s)
status=UNKNOWN
while :; do
  now=$(date +%s); elapsed=$(( (now-start)/60 ))
  if [ "$elapsed" -ge "$MAX" ]; then echo "TIMEOUT after ${elapsed}m"; exit 2; fi
  sleep 20
  raw=$(kaggle kernels status "$REF" 2>&1)
  status=$(printf '%s' "$raw" | grep -o '"[^"]*"' | tail -1 | tr -d '"' | sed 's/^KernelWorkerStatus\.//')
  echo "[$elapsed m] $status"
  case "$status" in
    COMPLETE) break ;;
    ERROR|CANCEL*|FAILED) echo "KERNEL FAILED"; break ;;
  esac
done
mkdir -p "$DIR/out"
kaggle kernels output "$REF" -p "$DIR/out" -o 2>&1 | tail -5
echo "== log tail =="
ls -la "$DIR/out" 2>/dev/null | head
tail -60 "$DIR/out"/*.log 2>/dev/null || true
