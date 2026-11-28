#!/usr/bin/env bash
# Next step: SigLIP so400m's image tower fine-tuned on the 2,077 real training charts (t2), 5 folds + final, same test.
set -euo pipefail
cd "$(dirname "$0")"
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
# ship the current code (pods unpack code/bundle.tgz): never a stale copy
tar czf /tmp/bundle.tgz --exclude=__pycache__ -C .. chartcheck
gcloud storage cp /tmp/bundle.tgz gs://garassino-ml-artifacts/project-mvps/code/bundle.tgz >/dev/null 2>&1
rm -f /tmp/bundle.tgz
out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime \
  --env KERAS_BACKEND=torch PRESET=siglip_so400m_patch14_384 SIZE=384 MIXED=1 TAG=siglip_ VARIANTS=imagenet TRACKS=t2 EPOCHS=4 LR=5e-5 BATCH=8 UNFREEZE=6 \
  --data charts.tar --pip "$PIPS" --budget 2900 --disk 40 --gpu "NVIDIA GeForce RTX 4090" 2>/dev/null | tail -1)
echo "$out" | tee -a pods.log runs_next.log
pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 55 > "watch-$run.log" 2>&1 &
