#!/usr/bin/env bash
# Collect the fair-setup and learning-curve runs (run_setups.sh, run_setups_cnn.sh, run_curve.sh)
# → ../chart-check/data/ft_fair/ (predictions only, no weights).
set -uo pipefail
cd "$(dirname "$0")"
G=gs://garassino-ml-artifacts/project-mvps/runs
D=../chart-check/data/ft_fair
mkdir -p $D
cat runs_setups.log runs_setups_cnn.log runs_curve.log 2>/dev/null | grep '"run": "' | while read -r line; do
  run=$(echo "$line" | grep -o '"run": "[^"]*"' | cut -d'"' -f4)
  status=$(gcloud storage cat "$G/$run/STATUS" 2>/dev/null || echo "not finished")
  echo "${line%% \{*} $run: $status"
  [ "$status" = "done" ] && gcloud storage cp "$G/$run/ft/*.npy" $D/ >/dev/null 2>&1
done
ls $D | wc -l
