#!/usr/bin/env bash
# Collect the OCR shards → ../chart-check/data/ocr/shards/, then merge them into data/ocr/ (features, box sets, texts).
set -uo pipefail
cd "$(dirname "$0")"
B=gs://garassino-ml-artifacts/project-mvps/runs
D=../chart-check/data/ocr/shards
mkdir -p $D
cat runs_ocr_shards.log runs_ocr_rest.log 2>/dev/null | grep "^ocr_shard " | while read -r _ k json; do
  f=$(grep -qF "$json" runs_ocr_rest.log 2>/dev/null && echo "ocr_rest_shard_$k.npz" || echo "ocr_shard_$k.npz")
  run=$(echo "$json" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  status=$(gcloud storage cat "$B/$run/STATUS" 2>/dev/null || echo "not finished")
  echo "shard $k $run: $status"
  [ "$status" = "done" ] && [ -f "$D/$f" ] || gcloud storage cp "$B/$run/$f" $D/ >/dev/null 2>&1
done
ls $D | wc -l
