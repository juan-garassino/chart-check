#!/usr/bin/env bash
# Launch the four Chart Check GPU jobs and a watcher for each (bash, so the job and env words split correctly).
set -euo pipefail
cd "$(dirname "$0")"
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
launch() {  # $1 job, $2 env assignment (Keras on the torch backend: the PyTorch image sees the GPU)
  out=$(uv run --frozen launch.py start --job "$1" --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime --env "$2" KERAS_BACKEND=torch --data charts.tar --pip "$PIPS" --budget 2900 --disk 40 2>/dev/null | tail -1)
  echo "$out" | tee -a pods.log
  pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
  run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 58 > "watch-$run.log" 2>&1 &
  sleep 2
}
launch chartcheck.gpu.embed ENCODERS=effb0,effb3,clip_b32,dinov2_base
launch chartcheck.gpu.embed ENCODERS=clip_l336,siglip_so400m
launch chartcheck.gpu.finetune TRACKS=t1
launch chartcheck.gpu.finetune TRACKS=t2
