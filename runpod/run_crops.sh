#!/usr/bin/env bash
# Zoomed views: frozen SigLIP so400m on 4 full-resolution quadrants of every real chart (data/crops from chartcheck.crops).
set -euo pipefail
cd "$(dirname "$0")"
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
# ship the current code (pods unpack code/bundle.tgz): never a stale copy
tar czf /tmp/bundle.tgz --exclude=__pycache__ -C .. chartcheck
gcloud storage cp /tmp/bundle.tgz gs://garassino-ml-artifacts/project-mvps/code/bundle.tgz >/dev/null 2>&1
rm -f /tmp/bundle.tgz
out=$(uv run --frozen launch.py start --job chartcheck.gpu.embed --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime \
  --env KERAS_BACKEND=torch CROPS=1 ENCODERS=siglip_so400m \
  --data crops.tar --pip "$PIPS" --budget 1800 --disk 40 --gpu "NVIDIA GeForce RTX 4090" 2>/dev/null | tail -1)
echo "$out" | tee -a pods.log runs_next.log
pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 35 > "watch-$run.log" 2>&1 &
