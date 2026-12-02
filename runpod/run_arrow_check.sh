#!/usr/bin/env bash
# Train from the Arrow datasets only (the team bucket's format): the pod gets arrow.tar (real + synth_13855), no charts.tar,
# rebuilds charts.parquet + img/ from it (chartcheck.gpu.from_arrow) and fine-tunes with the original settings:
#   EfficientNetB0 real only, track 1, seed 42   = data/ft_ocr  ocr0_s42_imagenet   (run_ocr_cnn.sh)
#   SigLIP         real only, track 1, seed 42   = data/ft_next siglip_imagenet      (run_siglip_t1.sh)
# Expect the same test numbers up to GPU noise.   Results: gs://.../runs/<run>/ft/test_t1_arrow_*.npy
set -uo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
G=gs://garassino-ml-artifacts/project-mvps
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow datasets"
IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
tar cf /tmp/arrow_c.tar -C ../chart-check data/arrow/real data/arrow/synth_13855 data/arrow/README.md
gcloud storage cp /tmp/arrow_c.tar $G/data/arrow.tar >/dev/null 2>&1 && rm -f /tmp/arrow_c.tar
tar czf /tmp/bundle_a.tgz --exclude=__pycache__ -C ../chart-check chartcheck -C ../hackernews hnintel
gcloud storage cp /tmp/bundle_a.tgz $G/code/bundle.tgz >/dev/null 2>&1 && rm -f /tmp/bundle_a.tgz
LOG=runs_arrow.log
field() { python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])" 2>/dev/null; }

launch() {  # launch <name> <gpu> "<env>"
  local name=$1 want=$2 envs=$3 out gpu pod run
  for try in 1 2 3 4 5 6; do
    out=$(uv run --frozen launch.py start --job chartcheck.gpu.from_arrow --image $IMAGE --env $envs --data arrow.tar \
      --pip "$PIPS" --budget 2900 --disk 40 --gpu "${want/any/NVIDIA RTX A5000}" 2>/dev/null | tail -1)
    gpu=$(echo "$out" | field gpu); pod=$(echo "$out" | field pod)
    [ "$gpu" = "$want" ] && break
    [ "$want" = any ] && [ -n "$pod" ] && break  # EfficientNetB0: any GPU, as in run_ocr_cnn.sh
    [ -n "$pod" ] && uv run --frozen launch.py stop "$pod" >/dev/null 2>&1
    echo "$name: no $want (got '${gpu:-none}'), retry $try in 5 min"; sleep 300; pod=""
  done
  [ -n "$pod" ] || { echo "gave up: $name" | tee -a $LOG; return; }
  echo "$name $out" | tee -a $LOG
  run=$(echo "$out" | field run)
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 55 > "watch-$run.log" 2>&1 &
  sleep 2
}

launch "arrow b0 t1 s42" any \
  "KERAS_BACKEND=torch VARIANTS=imagenet TRACKS=t1 SEED=42 OCR=0 TAG=arrow_b0_s42_ SAVE_MODEL=0"
launch "arrow sig t1 s42" "NVIDIA GeForce RTX 4090" \
  "KERAS_BACKEND=torch PRESET=siglip_so400m_patch14_384 SIZE=384 MIXED=1 TAG=arrow_sig_s42_ VARIANTS=imagenet TRACKS=t1 SAVE_MODEL=0 EPOCHS=4 LR=5e-5 BATCH=8 UNFREEZE=6"
wait
