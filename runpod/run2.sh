#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
launch() {
  out=$(uv run --frozen launch.py start --job "$1" --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime --env "$2" KERAS_BACKEND=torch --data charts.tar --pip "$PIPS" --budget 2900 --disk 40 2>/dev/null | tail -1)
  echo "$out" | tee -a pods.log
  pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
  run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 58 > "watch-$run.log" 2>&1 &
  sleep 2
}
launch chartcheck.gpu.embed ENCODERS=effb0,effb3,dinov2_base
launch chartcheck.gpu.embed ENCODERS=clip_l336,siglip_so400m
