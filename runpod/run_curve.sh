#!/usr/bin/env bash
# Learning curve: does adding real charts buy performance? Real only, image only, seeds 42 and 7.
# TRACKS=curve500,curve1000: the paper's 526 training charts + 500 / 1,000 of the 1,553 that track 2 moved out of the
# paper's test; test = the same 510 charts for every point (finetune.py curve_split). The end points (526 = "just drop
# them", 2,077 = "add them all") are the existing track 1 / track 2 runs, scored on the same 510 (chartcheck.curve).
set -uo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
G=gs://garassino-ml-artifacts/project-mvps
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
tar czf /tmp/bundle_cv.tgz --exclude=__pycache__ -C ../chart-check chartcheck -C ../hackernews hnintel
gcloud storage cp /tmp/bundle_cv.tgz $G/code/bundle.tgz >/dev/null 2>&1 && rm -f /tmp/bundle_cv.tgz
COMMON="KERAS_BACKEND=torch SAVE_MODEL=0 AUX=joint OCR=0 VARIANTS=imagenet TRACKS=curve500,curve1000"
LOG=runs_curve.log
wait_slot() { while [ "$(uv run --frozen launch.py pods 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 8 ]; do sleep 60; done; }
field() { python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])" 2>/dev/null; }
launch() {  # launch <name> <gpu> "<env>"; skips what is already launched, retries up to 6 times
  local out pod run
  grep -qF "$1 {" $LOG 2>/dev/null && return
  for try in 1 2 3 4 5 6; do
    wait_slot
    out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image $IMAGE --env $3 --data charts.tar \
      --pip "$PIPS" --budget 2900 --disk 40 --gpu "$2" 2>/dev/null | tail -1)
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
  launch "curve sig $s" "NVIDIA GeForce RTX 4090" "$COMMON SEED=$s TAG=curve_sig_s${s}_ PRESET=siglip_so400m_patch14_384 SIZE=384 MIXED=1 EPOCHS=4 LR=5e-5 BATCH=8 UNFREEZE=6"
  launch "curve b0 $s" "NVIDIA RTX A5000" "$COMMON SEED=$s TAG=curve_b0_s${s}_"
  launch "curve cnn $s" "NVIDIA RTX A5000" "$COMMON SEED=$s TAG=curve_cnn_s${s}_ PRESET=scratch EPOCHS=25 LR=1e-3"
done
