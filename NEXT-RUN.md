# Next run: train with fewer issue labels

Written 2026-11-30 on a machine without the data. Do this on the machine that has `data/` (images, `data/emb/`,
`data/ft*/`) and RunPod access. Nothing here has been run yet.

## Goal

Train the same models with fewer issue labels and compare them with the 12-label results, on the same test charts.

| variant | drop | keeps | why |
|---|---|---|---|
| **A (main)** | inappropriate item order, inverted axis, inappropriate axis range | 9 issues | fewest real training charts (t1: 8, 7, 5). Chosen by count, not by test score |
| B (comparison) | misrepresentation, inappropriate axis range, inappropriate use of pie chart, inappropriate use of line chart, discretized continuous variable | 7 issues | the issues a difficulty table marks as "high risk for an image-only classifier". Tests that guess |

## Rules (keep the test comparable)

1. **Drop labels, never charts.** Every chart stays in train and test.
2. **`misleading` stays "has any of the 12 issues".** A chart whose only issue is a dropped one is still
   `misleading = 1`. So recall at 10% false alarms stays comparable with `reports/ladder_v1.json` and the paper.
3. Test labels never change. Data version v1 only (no curation in this run).
4. **Hit@2**: score it on misleading charts with at least one kept issue. Report how many misleading charts were left
   out because all their issues were dropped.

## Code changes

One env var, `DROP_LABELS` (comma-separated label names, empty = today's behaviour).

- `chartcheck/ml_logic/data.py`: rename the full list to `ALL_LABELS` (12). Still build a column for **all 12** in
  `charts.parquet` and compute `misleading` from all 12 (line 130 already does). Then
  `LABELS = [l for l in ALL_LABELS if l not in DROP_LABELS]` and `FOCUS = [l for l in ALL_LABELS[:4] if l in LABELS]`.
  Fail loudly on an unknown name in `DROP_LABELS`.
- `chartcheck/ml_logic/metrics.py`: `TARGETS = ["misleading", *LABELS]` follows on its own. Apply rule 4 in the
  Hit@k code (lines ~48 and ~106).
- `chartcheck/gpu/finetune.py` has its own copy of `LABELS` (the GPU job is self-contained): read `DROP_LABELS` there
  too, so the last layer becomes `Dense(10, sigmoid)` for A and `Dense(8, sigmoid)` for B. Pass it to the pod with
  `--env DROP_LABELS=...`.
- Keep `ALL_LABELS` in `vlm.py`, `review_llm.py` and `curate.py` (Haiku's cached answers and the curation use all 12).
  No new LLM calls.
- `ladder.py` / `next_steps.py`: add a `RUN_TAG` env var to the output name (`reports/ladder_v1_drop3.json`), so
  nothing overwrites the 12-label reports.
- **Regression check**: with `DROP_LABELS` empty, `DATA_VERSION=v1 uv run python -m chartcheck.ladder` must give the
  same numbers as `reports/ladder_v1.json`.

## Runs

```bash
# A: 9 issues
export DROP_LABELS="inappropriate item order,inverted axis,inappropriate axis range" RUN_TAG=drop3
#    frozen encoders + logistic: CPU, reuses data/emb/ (no new embeddings needed)
DATA_VERSION=v1 uv run python -m chartcheck.ladder
#    fine-tuned EfficientNetB0 (shared head, so it must be retrained): RunPod, then FT_DIR=data/ft_drop3 for the ladder
#    fine-tuned SigLIP: runpod/run_siglip_t1.sh and run_siglip.sh with DROP_LABELS added to the env
uv run python -m chartcheck.next_steps

# B: 7 issues, same steps
export DROP_LABELS="misrepresentation,inappropriate axis range,inappropriate use of pie chart,inappropriate use of line chart,discretized continuous variable" RUN_TAG=drop5
```

Note: the per-label logistic models are independent, so the kept labels' logistic scores should come out identical
to the 12-label run. Only Hit@2, the stacks and the fine-tuned networks (shared last layer) can change. If a kept
label's logistic score changes, something is wrong.

## What to report

- Per variant, against the 12-label run, same test charts, paired 95% intervals: recall at 10% false alarms, Hit@2,
  per-label PR-AUC. Both tracks (t1, t2).
- The "expected vs measured" table: difficulty guess per issue vs measured PR-AUC (see context below).
- Results as JSON in `reports/`, a short section in `README.md`, one row per variant in `reports/versions.md`.

## Context from the 2026-11-30 analysis

- **Real train vs real test have the same label mix** (e.g. misrepresentation 32% / 33%, item order 1.5% / 1.5%).
  The mismatch is **real vs synthetic**: synthetic has few of the big real labels (misrepresentation 5.5%, 3D 2.1%,
  truncated axis 0.7%) and many of the ones we drop in A (inverted axis 11.9%, item order 8.4%, axis range 3.8%,
  tick intervals 15.7%). So in A the synthetic pretraining loses its best-covered labels: check whether the synthetic
  step still helps the CNN.
- Measured per-label test PR-AUC of the best pure ML model (E15), t1 / t2:
  3D 0.64 / 0.84 · dual axis 0.32 / 0.47 · truncated axis 0.34 / 0.45 · tick intervals 0.23 / 0.40 ·
  binning 0.19 / 0.34 · inverted axis 0.08 / 0.14 · item order 0.04 / 0.06 (≈ chance) ·
  misrepresentation 0.74 / 0.82 (but only 2.3× its 33% base rate) · pie 0.21 / 0.38 · line chart 0.08 / 0.26 ·
  axis range 0.24 / 0.09 (5-23 test charts) · discretized variable 0.59 / 0.82 (30-43× chance).
  The difficulty table was wrong on two: discretized variable is one of the easiest, item order the hardest.
- Paper comparison in **our** metric (from the paper's precision and recall, 1,441 misleading / 636 clean test
  charts): GPT-o3 catches 90% with 32% false alarms, GPT-4.1 94% with 39%, the paper's image classifier 88% with
  71%. Our pure ML stack: 90% at 10%.
