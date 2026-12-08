#!/usr/bin/env bash
# Push a Kaggle kernel, poll it to completion, download its output.
# usage: scripts/kaggle_run.sh <kernel-dir> [timeout-minutes]
#
# Hardening note: this used to be able to hang for ~18 hours. Two bugs:
#   1. the deadline was only checked at the top of the loop, so a single
#      `kaggle kernels status` that blocked in DNS resolution blew straight
#      past it (observed: 69 m -> 1091 m inside one call);
#   2. a status line that failed to parse fell through every `case` arm and
#      silently retried forever.
# Every remote call is now wrapped in `timeout`, the deadline is re-checked
# after each one, and consecutive unparseable results abort the run.
set -uo pipefail
DIR=$(cd "$1" && pwd)
MAX=${2:-45}
POLL=${POLL:-20}
CALL_TIMEOUT=${CALL_TIMEOUT:-120}   # hard cap per kaggle invocation
MAX_BAD=${MAX_BAD:-6}               # consecutive unparseable statuses -> abort
REF=$(python3 - "$DIR/kernel-metadata.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))["id"])
PY
)
echo "== kernel: $REF  dir: $DIR  limit: ${MAX}m  call-timeout: ${CALL_TIMEOUT}s"

if ! timeout "$CALL_TIMEOUT" kaggle kernels push -p "$DIR" 2>&1 | tee /tmp/kgl_push.log; then
  echo "PUSH FAILED (or timed out)"; exit 1
fi

t0=$(date +%s)
deadline=$(( t0 + MAX * 60 ))
status=UNKNOWN
bad=0

while :; do
  now=$(date +%s)
  elapsed=$(( (now - t0) / 60 ))
  if [ "$now" -ge "$deadline" ]; then
    echo "TIMEOUT after ${elapsed}m (limit ${MAX}m)"; exit 2
  fi

  raw=$(timeout "$CALL_TIMEOUT" kaggle kernels status "$REF" 2>&1)
  rc=$?
  status=$(printf '%s' "$raw" | grep -o '"[^"]*"' | tail -1 | tr -d '"' \
             | sed 's/^KernelWorkerStatus\.//')

  case "$status" in
    QUEUED|RUNNING|COMPLETE|ERROR|FAILED|CANCEL*)
      bad=0
      echo "[$elapsed m] $status"
      ;;
    *)
      bad=$(( bad + 1 ))
      echo "[$elapsed m] NO STATUS (rc=$rc, $bad/$MAX_BAD): $(printf '%s' "$raw" | tail -1)"
      if [ "$bad" -ge "$MAX_BAD" ]; then
        echo "GIVING UP: cannot reach the Kaggle API"; exit 3
      fi
      sleep "$POLL"
      continue
      ;;
  esac

  case "$status" in
    COMPLETE) break ;;
    ERROR|FAILED) echo "KERNEL FAILED"; break ;;
  esac
  sleep "$POLL"
done

mkdir -p "$DIR/out"
timeout "$CALL_TIMEOUT" kaggle kernels output "$REF" -p "$DIR/out" -o 2>&1 | tail -5
echo "== output =="
ls -la "$DIR/out" 2>/dev/null | head
tail -60 "$DIR/out"/*.log 2>/dev/null || true
