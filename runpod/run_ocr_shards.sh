#!/usr/bin/env bash
# RapidOCR on every real chart + 6,000 synthetic ones (chartcheck/ocr.py chart_list), split over N pods
# (~11 CPU-seconds per chart: 8,599 charts ≈ 26 CPU-hours). One process per vCPU, one ONNX thread each.
# Needs raw_ocr.tar in storage (ocr.py --tar-list). Then: ./get_ocr_shards.sh → ../chart-check/data/ocr/shards/ → merge.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
N=${N:-10}
PART=${PART:-all}  # PART=rest: the synthetic charts the first pass did not read (needs raw_ocr_rest.tar)
RAW=$([ "$PART" = rest ] && echo raw_ocr_rest.tar || echo raw_ocr.tar)
LOG=$([ "$PART" = rest ] && echo runs_ocr_rest.log || echo runs_ocr_shards.log)
PIPS="rapidocr onnxruntime pandas pyarrow pillow imagehash scikit-learn"
tar czf /tmp/bundle_o.tgz --exclude=__pycache__ -C ../chart-check chartcheck -C ../hackernews hnintel
gcloud storage cp /tmp/bundle_o.tgz gs://garassino-ml-artifacts/project-mvps/code/bundle.tgz >/dev/null 2>&1 && rm -f /tmp/bundle_o.tgz
wait_slot() { while [ "$(uv run --frozen launch.py pods 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 8 ]; do sleep 60; done; }
for k in ${SHARDS:-$(seq 0 $((N - 1)))}; do
  wait_slot
  out=$(uv run --frozen launch.py start --job chartcheck.gpu.ocr_shard --image python:3.12-slim \
    --env SHARD=$k NSHARDS=$N OCR_PART=$PART --data charts.tar $RAW --pip "$PIPS" --budget 2700 --disk 30 \
    --gpu "NVIDIA RTX A5000" 2>/dev/null | tail -1)
  echo "ocr_shard $k $out" | tee -a $LOG
  pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
  run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 52 > "watch-$run.log" 2>&1 &
  sleep 2
done
