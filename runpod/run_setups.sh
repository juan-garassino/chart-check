#!/usr/bin/env bash
# Fair setups (chartcheck/compare_setups.py): every model gets the same data, so models compare like for like.
#   A  real only        the track's real training charts (526 / 2,077). EfficientNetB0 (all OCR modes, seeds 42 + 7) and
#                       SigLIP seed 42 already exist (data/ft_ocr, data/ft_next): here only SigLIP seed 7.
#   B  synthetic only   the paper's protocol: all 11,997 synthetic training charts, no real chart (STAGE=pretrain);
#                       the network scores every real chart and is handed on as data/pre_<TAG>.tar
#   C  synthetic → real B's network fine-tuned on each track's real training charts (PRETRAINED)
# EfficientNetB0: OCR 0 1 boxes layout × seeds 42 7. SigLIP: OCR 0 layout × seeds 42 7 (budget). AUX=joint everywhere:
# on synthetic charts every model learns the same 13 targets + 4 axis facts. Needs every synthetic chart OCR'd.
set -uo pipefail
cd "$(dirname "$0")"
[ -f .gpu_paused ] && { echo "GPU launches paused (rm runpod/.gpu_paused to allow)"; exit 0; }
(cd ../chart-check && uv run --frozen python -c "
import numpy as np, pandas as pd
df = pd.read_parquet('data/charts.parquet'); r = np.load('data/ocr/read.npy')
assert r[(df.source == 'synth').to_numpy()].all(), 'not every synthetic chart is OCR-read: merge the rest first'") || exit 1
G=gs://garassino-ml-artifacts/project-mvps
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow pillow"
IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
tar cf /tmp/ocr_f.tar -C ../chart-check data/ocr/axis_features.npy data/ocr/boxes.npy data/ocr/layout.npy data/ocr/read.npy
gcloud storage cp /tmp/ocr_f.tar $G/data/ocr.tar >/dev/null 2>&1 && rm -f /tmp/ocr_f.tar
tar czf /tmp/bundle_f.tgz --exclude=__pycache__ -C ../chart-check chartcheck -C ../hackernews hnintel
gcloud storage cp /tmp/bundle_f.tgz $G/code/bundle.tgz >/dev/null 2>&1 && rm -f /tmp/bundle_f.tgz
COMMON="KERAS_BACKEND=torch SAVE_MODEL=0 AUX=joint"
ENV_b0="$COMMON"
ENV_sig="$COMMON PRESET=siglip_so400m_patch14_384 SIZE=384 MIXED=1 EPOCHS=4 LR=5e-5 BATCH=8 UNFREEZE=6 PRE_EPOCHS=2 PRE_LR=5e-5"
MODES_b0="0 1 boxes layout"
MODES_sig="0 layout"
LOG=runs_setups.log
wait_slot() { while [ "$(uv run --frozen launch.py pods 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))")" -ge 8 ]; do sleep 60; done; }
field() { python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])" 2>/dev/null; }

launch() {  # launch <name> <family b0|sig> "<env>" "<data tars>": SigLIP needs a 4090 (other GPUs are stopped, retried)
  local name=$1 fam=$2 envs=$3 data=$4 want out gpu pod run
  want=$([ "$fam" = sig ] && echo "NVIDIA GeForce RTX 4090" || echo "NVIDIA RTX A5000")
  for try in 1 2 3 4 5 6; do
    wait_slot
    out=$(uv run --frozen launch.py start --job chartcheck.gpu.finetune --image $IMAGE --env $envs --data $data \
      --pip "$PIPS" --budget 2900 --disk 40 --gpu "$want" 2>/dev/null | tail -1)
    gpu=$(echo "$out" | field gpu); pod=$(echo "$out" | field pod)
    [ "$fam" = b0 ] && [ -n "$pod" ] && break
    [ "$gpu" = "NVIDIA GeForce RTX 4090" ] && break
    [ -n "$pod" ] && uv run --frozen launch.py stop "$pod" >/dev/null 2>&1
    echo "$name: no 4090 (got '${gpu:-none}'), retry $try in 5 min"; sleep 300; pod=""
  done
  [ -n "$pod" ] || { echo "gave up: $name" | tee -a $LOG; return; }
  echo "$name $out" | tee -a $LOG
  run=$(echo "$out" | field run)
  nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 55 > "watch-$run.log" 2>&1 &
  sleep 2
}

# B: synthetic only (one network per model, version and seed; shared by both tracks)
for fam in sig b0; do m_var=MODES_$fam; e_var=ENV_$fam; for m in ${!m_var}; do for s in 42 7; do
  tag=fair_${fam}_ocr${m}_s${s}_
  launch "B $fam $m $s $tag" $fam "${!e_var} OCR=$m SEED=$s STAGE=pretrain VARIANTS=synth TAG=$tag" "charts.tar ocr.tar"
done; done; done
# A: real only, SigLIP seed 7
for m in $MODES_sig; do for t in t1 t2; do
  launch "A sig $m 7 fair_sig_ocr${m}_s7_ $t" sig "$ENV_sig OCR=$m SEED=7 VARIANTS=imagenet TRACKS=$t TAG=fair_sig_ocr${m}_s7_" "charts.tar ocr.tar"
done; done
# C: as each B network finishes, hand it on and fine-tune it on real charts (EfficientNetB0: both tracks in one pod)
declare -A handled
while true; do
  left=0
  while read -r _ fam m s tag json; do
    [ -n "${handled[$tag]:-}" ] && continue
    run=$(echo "$json" | field run)
    status=$(gcloud storage cat "$G/runs/$run/STATUS" 2>/dev/null || echo "")
    case "$status" in
      done)
        handled[$tag]=1
        gcloud storage cp "$G/runs/$run/pre_$tag.tar" "$G/data/pre_$tag.tar" >/dev/null 2>&1 || { echo "no weights for $tag" | tee -a $LOG; continue; }
        e_var=ENV_$fam
        envs="${!e_var} OCR=$m SEED=$s VARIANTS=synth TAG=$tag PRETRAINED=data/pre/pretrained_synth_$tag.weights.h5"
        if [ "$fam" = b0 ]; then launch "C $fam $m $s $tag t1,t2" b0 "$envs TRACKS=t1,t2" "charts.tar ocr.tar pre_$tag.tar"
        else for t in t1 t2; do launch "C $fam $m $s $tag $t" sig "$envs TRACKS=$t" "charts.tar ocr.tar pre_$tag.tar"; done; fi ;;
      failed*) handled[$tag]=1; echo "failed B, no C: $tag ($status)" | tee -a $LOG ;;
      *) left=$((left + 1)) ;;
    esac
  done < <(grep "^B " $LOG)
  [ $left -eq 0 ] && break
  sleep 120
done
echo "all launched; collect with ./get_setups.sh"
