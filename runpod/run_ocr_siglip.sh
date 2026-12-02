#!/usr/bin/env bash
# Fine-tuned SigLIP so400m with OCR as a second input, trained end to end (same settings and seed as the image-only
# run in data/ft_next/, which is the baseline): OCR=1 the 12 rule features, OCR=boxes the raw box set. Both tracks.
# Waits for data/ocr/boxes.npy. A 4090 is required (an A5000 ran out of time on track 2): other GPUs are stopped and retried.
set -uo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
until [ -f ../chart-check/data/ocr/layout.npy ]; do sleep 60; done
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
tar cf /tmp/ocr_s.tar -C ../chart-check data/ocr/axis_features.npy data/ocr/boxes.npy data/ocr/layout.npy data/ocr/read.npy
gcloud storage cp /tmp/ocr_s.tar gs://garassino-ml-artifacts/project-mvps/data/ocr.tar >/dev/null 2>&1 && rm -f /tmp/ocr_s.tar
tar czf /tmp/bundle_s.tgz --exclude=__pycache__ -C ../chart-check chartcheck -C ../hackernews hnintel
gcloud storage cp /tmp/bundle_s.tgz gs://garassino-ml-artifacts/project-mvps/code/bundle.tgz >/dev/null 2>&1 && rm -f /tmp/bundle_s.tgz
wait_slot() { while [ "$(uv run --frozen launch.py pods 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 8 ]; do sleep 60; done; }
for t in t1 t2; do for ocr in ${MODES:-1 boxes layout}; do
  for try in 1 2 3 4 5 6; do
    wait_slot
    out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image $IMAGE \
      --env KERAS_BACKEND=torch PRESET=siglip_so400m_patch14_384 SIZE=384 MIXED=1 TAG=ocr${ocr}_siglip_ VARIANTS=imagenet \
      TRACKS=$t SAVE_MODEL=0 EPOCHS=4 LR=5e-5 BATCH=8 UNFREEZE=6 OCR=$ocr \
      --data charts.tar ocr.tar --pip "$PIPS" --budget 2900 --disk 40 --gpu "NVIDIA GeForce RTX 4090" 2>/dev/null | tail -1)
    gpu=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['gpu'])" 2>/dev/null)
    pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])" 2>/dev/null)
    if [ "$gpu" = "NVIDIA GeForce RTX 4090" ]; then break; fi
    [ -n "$pod" ] && uv run --frozen launch.py stop "$pod" >/dev/null 2>&1
    echo "no 4090 (got '${gpu:-none}'), retry $try in 5 min"; sleep 300
  done
  [ "$gpu" = "NVIDIA GeForce RTX 4090" ] || { echo "gave up: ${t}_ocr${ocr}_siglip"; continue; }
  echo "ocr_siglip ${t}_ocr${ocr}_siglip $out" | tee -a runs_ocr_siglip.log
  run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 55 > "watch-$run.log" 2>&1 &
  sleep 2
done; done
