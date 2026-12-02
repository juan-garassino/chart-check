#!/usr/bin/env bash
# EfficientNetB0 (ImageNet start, the team's model) with and without OCR as a second input, trained end to end:
#   OCR=0 image only · OCR=1 the 12 rule features → Dense(32) · OCR=boxes the raw box set (64 x 7) → per-box Dense → mean
# Two seeds each, so the OCR effect can be told apart from run-to-run noise. Needs data/ocr/axis_features.npy
# (uv run --with rapidocr --with onnxruntime python -m chartcheck.ocr). Then: ./get_ocr_cnn.sh
set -euo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
test -f ../chart-check/data/ocr/layout.npy || { echo "no OCR features yet" >&2; exit 1; }
tar cf /tmp/ocr.tar -C ../chart-check data/ocr/axis_features.npy data/ocr/boxes.npy data/ocr/layout.npy data/ocr/read.npy
gcloud storage cp /tmp/ocr.tar gs://garassino-ml-artifacts/project-mvps/data/ocr.tar >/dev/null 2>&1 && rm -f /tmp/ocr.tar
tar czf /tmp/bundle.tgz --exclude=__pycache__ -C ../chart-check chartcheck -C ../hackernews hnintel
gcloud storage cp /tmp/bundle.tgz gs://garassino-ml-artifacts/project-mvps/code/bundle.tgz >/dev/null 2>&1 && rm -f /tmp/bundle.tgz
wait_slot() { while [ "$(uv run --frozen launch.py pods 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 8 ]; do sleep 60; done; }
for t in t1 t2; do for seed in 42 7; do for ocr in ${MODES:-0 1 boxes layout}; do
  wait_slot
  out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image $IMAGE \
    --env KERAS_BACKEND=torch VARIANTS=imagenet TRACKS=$t SEED=$seed OCR=$ocr TAG=ocr${ocr}_s${seed}_ SAVE_MODEL=0 \
    --data charts.tar ocr.tar --pip "$PIPS" --budget 2400 --disk 40 --gpu "NVIDIA RTX A5000" 2>/dev/null | tail -1)
  echo "ocr_cnn ${t}_ocr${ocr}_s${seed} $out" | tee -a runs_ocr_cnn.log
  pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
  run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 48 > "watch-$run.log" 2>&1 &
  sleep 2
done; done; done
