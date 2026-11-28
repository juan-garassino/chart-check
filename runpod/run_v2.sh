#!/usr/bin/env bash
# Dataset v2 (curated): the same CNN variants as v1, fitted again. bash so the env words split.
set -euo pipefail
cd "$(dirname "$0")"
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
launch() {
  out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime --env KERAS_BACKEND=torch CURATED=1 "$@" --data charts.tar charts_v2.tar --pip "$PIPS" --budget 3200 --disk 40 --gpu "NVIDIA GeForce RTX 4090" 2>/dev/null | tail -1)
  echo "$out" | tee -a pods.log runs_v2.log
  pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
  run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 60 > "watch-$run.log" 2>&1 &
  sleep 2
}
launch VARIANTS=synth TRACKS=t1,t2
launch PRESET=efficientnet_b3_ra2_imagenet SIZE=300 BALANCE=1 TAG=b3bal_ VARIANTS=synth EPOCHS=10 BATCH=16 TRACKS=t1
launch PRESET=efficientnet_b3_ra2_imagenet SIZE=300 BALANCE=1 TAG=b3bal_ VARIANTS=synth EPOCHS=10 BATCH=16 TRACKS=t2
launch PRESET=scratch TAG=scratch_ EPOCHS=25 LR=1e-3 VARIANTS=synth TRACKS=t1,t2
