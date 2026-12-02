#!/usr/bin/env bash
# Learning curve WITH synthetic pretraining: the synthetic-only networks of run_setups*.sh (data/pre_fair_*_ocr0_s*_.tar)
# fine-tuned on 526 + 500 / 1,000 real charts, the same 510 test charts as run_curve.sh. End points: the track 1 / 2
# "synthetic → real" runs. Image only, seeds 42 and 7.
set -uo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
COMMON="KERAS_BACKEND=torch SAVE_MODEL=0 AUX=joint OCR=0 VARIANTS=synth TRACKS=curve500,curve1000"
LOG=runs_curve.log
wait_slot() { while [ "$(uv run --frozen launch.py pods 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 8 ]; do sleep 60; done; }
field() { python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])" 2>/dev/null; }
launch() {  # launch <name> <gpu> "<env>" <tag>
  local out pod run
  grep -qF "$1 {" $LOG 2>/dev/null && return
  for try in 1 2 3 4 5 6; do
    wait_slot
    out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image $IMAGE --env $3 PRETRAINED=data/pre/pretrained_synth_$4.weights.h5 TAG=$4 \
      --data charts.tar pre_$4.tar --pip "$PIPS" --budget 2900 --disk 40 --gpu "$2" 2>/dev/null | tail -1)
    pod=$(echo "$out" | field pod)
    [ -n "$pod" ] && break
    echo "$1: no GPU, retry $try in 3 min"; sleep 180
  done
  [ -n "$pod" ] || { echo "gave up: $1" | tee -a $LOG; return; }
  echo "$1 $out" | tee -a $LOG
  run=$(echo "$out" | field run)
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 55 > "watch-$run.log" 2>&1 &
  sleep 2
}
for s in 42 7; do
  launch "curveC sig $s" "NVIDIA GeForce RTX 4090" "$COMMON SEED=$s PRESET=siglip_so400m_patch14_384 SIZE=384 MIXED=1 EPOCHS=4 LR=5e-5 BATCH=8 UNFREEZE=6" fair_sig_ocr0_s${s}_
  launch "curveC b0 $s" "NVIDIA RTX A5000" "$COMMON SEED=$s" fair_b0_ocr0_s${s}_
  launch "curveC cnn $s" "NVIDIA RTX A5000" "$COMMON SEED=$s PRESET=scratch EPOCHS=25 LR=1e-3" fair_cnn_ocr0_s${s}_
done
