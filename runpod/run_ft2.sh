#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
launch() {  # all arguments: env assignments
  out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime --env KERAS_BACKEND=torch "$@" --data charts.tar --pip "$PIPS" --budget 3000 --disk 40 2>/dev/null | tail -1)
  echo "$out" | tee -a pods.log
  pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
  run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 58 > "watch-$run.log" 2>&1 &
  sleep 2
}
B3="PRESET=efficientnet_b3_ra2_imagenet SIZE=300 BALANCE=1 TAG=b3bal_ VARIANTS=synth EPOCHS=10"
launch $B3 TRACKS=t1
launch $B3 TRACKS=t2
launch BALANCE=1 TAG=b0bal_ VARIANTS=synth TRACKS=t1,t2
