#!/usr/bin/env bash
# Stage src/t4lora + build/*.cubin as a Kaggle dataset, create or version it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DS="$ROOT/dist/dataset"
ID="monktelv31/t4lora-src"
rm -rf "$DS/t4lora"
mkdir -p "$DS/t4lora/cubins"
cp "$ROOT"/src/t4lora/*.py "$DS/t4lora/"
cp "$ROOT"/build/*.cubin "$DS/t4lora/cubins/"
cat > "$DS/dataset-metadata.json" <<EOF
{
  "title": "t4lora src",
  "id": "$ID",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
find "$DS" -type f | sed "s|$ROOT/||"
if kaggle datasets status "$ID" >/dev/null 2>&1; then
  echo "== versioning dataset $ID"
  kaggle datasets version -p "$DS" -r zip -m "src $(date +%H%M%S)" --quiet
else
  echo "== creating dataset $ID"
  kaggle datasets create -p "$DS" -r zip --quiet
fi
echo "== status"
sleep 5
kaggle datasets status "$ID" || true
