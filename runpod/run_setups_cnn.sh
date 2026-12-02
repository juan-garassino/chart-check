#!/usr/bin/env bash
# Fair setups for the small CNN from scratch (the same A / B / C as run_setups.sh, image only, seeds 42 and 7):
#   A real only (random start), B synthetic only (STAGE=pretrain), C B's network fine-tuned on real charts.
# Same settings as the ladder's scratch CNN (25 epochs, LR 1e-3; synthetic stage 8 epochs at 1e-3), AUX=joint.
set -uo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
G=gs://garassino-ml-artifacts/project-mvps
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
tar czf /tmp/bundle_c.tgz --exclude=__pycache__ -C ../chart-check chartcheck -C ../hackernews hnintel
gcloud storage cp /tmp/bundle_c.tgz $G/code/bundle.tgz >/dev/null 2>&1 && rm -f /tmp/bundle_c.tgz
ENV="KERAS_BACKEND=torch SAVE_MODEL=0 AUX=joint PRESET=scratch EPOCHS=25 LR=1e-3 OCR=0"
LOG=runs_setups_cnn.log
wait_slot() { while [ "$(uv run --frozen launch.py pods 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 8 ]; do sleep 60; done; }
field() { python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])" 2>/dev/null; }
launch() {  # launch <name> "<env>" "<data tars>"
  local out pod run
  grep -qF "$1 {" $LOG 2>/dev/null && return  # already launched (a rerun only fills the gaps)
  wait_slot
  out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image $IMAGE --env $2 --data $3 \
    --pip "$PIPS" --budget 2900 --disk 40 --gpu "NVIDIA RTX A5000" 2>/dev/null | tail -1)
  pod=$(echo "$out" | field pod)
  [ -n "$pod" ] || { echo "gave up: $1" | tee -a $LOG; return; }
  echo "$1 $out" | tee -a $LOG
  run=$(echo "$out" | field run)
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 55 > "watch-$run.log" 2>&1 &
  sleep 2
}
for s in 42 7; do
  tag=fair_cnn_ocr0_s${s}_
  launch "B cnn 0 $s $tag" "$ENV SEED=$s STAGE=pretrain VARIANTS=synth TAG=$tag" "charts.tar"
  launch "A cnn 0 $s $tag t1,t2" "$ENV SEED=$s VARIANTS=imagenet TRACKS=t1,t2 TAG=$tag" "charts.tar"
done
declare -A handled
while true; do
  left=0
  while read -r _ fam m s tag json; do
    [ -n "${handled[$tag]:-}" ] && continue
    run=$(echo "$json" | field run)
    status=$(gcloud storage cat "$G/runs/$run/STATUS" 2>/dev/null || echo "")
    case "$status" in
      done) handled[$tag]=1
        gcloud storage cp "$G/runs/$run/pre_$tag.tar" "$G/data/pre_$tag.tar" >/dev/null 2>&1 || { echo "no weights for $tag" | tee -a $LOG; continue; }
        launch "C cnn 0 $s $tag t1,t2" "$ENV SEED=$s VARIANTS=synth TRACKS=t1,t2 TAG=$tag PRETRAINED=data/pre/pretrained_synth_$tag.weights.h5" "charts.tar pre_$tag.tar" ;;
      failed*) handled[$tag]=1; echo "failed B, no C: $tag ($status)" | tee -a $LOG ;;
      *) left=$((left + 1)) ;;
    esac
  done < <(grep "^B .* {" $LOG)
  [ $left -eq 0 ] && break
  sleep 120
done
echo "all launched; collect with ./get_setups.sh"
