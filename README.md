# Chart Check: is this chart misleading? (reference MVP, private)

Upload a chart, get back "misleading or not" and which design issues (12 labels from the Misviz paper, ACL 2026). This
folder is Juan's reference build for the team's project: data, every model on the slides and more, scored on test
data that nothing was tuned on. **Private**: the Misviz images are not ours (academic use only). Labels CC BY-SA,
code Apache-2.0 (arXiv 2508.21675).

## Results in one table (official test, 2,073 real charts never used for any choice)

| step | what it is | recall at 10% false alarms | Hit@2 | macro-F1 | ROC inside reddit |
|---|---|---|---|---|---|
| baseline | always the label rates | 0.000 | 0.631 | 0.410 | 0.500 |
| shortcut | website only, no image | 0.758 | 0.692 | 0.803 | 0.500 |
| from scratch | small CNN, real charts only | 0.361 | 0.460 | 0.641 | 0.703 |
| transfer (slides' baseline) | frozen EfficientNetB0 + logistic per label | 0.574 | 0.741 | 0.730 | 0.798 |
| transfer, better encoders | frozen SigLIP so400m + CLIP L/14-336 + logistic | 0.858 | 0.773 | 0.853 | 0.946 |
| fine-tuned (slides' challenger) | EfficientNetB0, synthetic pretraining → real | 0.605 | 0.735 | 0.766 | 0.821 |
| LLM, no training | Claude Haiku 5.5 zero-shot | 0.601 | 0.846 | 0.701 | 0.767 |
| LLM as a feature maker | image embeddings + Haiku's chart facts | 0.908 | 0.865 | 0.878 | 0.964 |
| 🔧 fine-tuned | SigLIP so400m, last 6 blocks (GPU) | 0.897 | 0.810 | – | – |
| **final, pure ML** | **stack: frozen encoders + CNN + fine-tuned SigLIP + zoomed views** | **0.904** | **0.834** | – | – |
| 🤖 comparison only | stack with Haiku (zero-shot + its chart facts) | 0.915 | 0.888 | 0.892 | 0.968 |

The final pure ML model beats the team's baseline by +33 points caught (57% → 90%). The LLM stack (comparison only)
beats the dummy, the website-only model and the slides' baseline on every metric checked, with
paired 95% intervals above zero (`reports/ladder_v1.json` → `versus_baselines`), both on out-of-fold training data
and on the test.

Context from the paper (same official test, binary macro-F1 in %): frozen encoder trained on synthetic data 58.7,
GPT-4.1 zero-shot 79.6. Ours: **89.2**, mostly because we train on real charts and use an LLM's reading of the chart
as features instead of as the final answer. 4 of the 2,077 test images could not be downloaded.

### The metrics (and why not accuracy)

- **Recall at 10% false alarms** (main): set the threshold so 1 in 10 clean charts gets a warning, count the
  misleading charts caught. A design checker that cries wolf on clean charts is useless.
- **Hit@2**: for misleading charts, is a true issue among the top 2 labels shown? This is what the user reads.
- **ROC inside reddit**: the same website, both classes. The website alone gives 0.5 here, so this is the honest
  check that the model reads the chart and not where it comes from.
- Macro-F1 / accuracy only to compare with the paper. Per-label PR-AUC for the 4 labels with enough examples
  (misrepresentation, 3D, truncated axis, inappropriate pie). Bootstrap intervals resample near-duplicate groups.

## Two tracks

- **t1, as on the slides**: train on the paper's dev + val (526 real charts) + synthetic; test = the paper's official
  test (2,073). Comparable with the paper.
- **t2, more real data**: all real charts re-split; sealed test 522 (20%, drawn from the official test, stratified by
  label and website), training pool 2,077. Same steps; final model on t2: recall 0.920, Hit@2 0.915, ROC 0.979.

Choices (thresholds, which rung wins) are made on grouped 5-fold cross-validation inside the training charts
(near-duplicates in one fold). The test is scored once per data version.

## What the data taught us

1. **The website shortcut.** 4 sites hold 98% of the charts; tumblr is 100% misleading, github 99%. A model that only
  sees the website scores 0.76 recall. Everything is also reported inside one website and without tumblr.
2. **Real beats synthetic.** 526 real charts beat 13,855 synthetic ones. The synthetic tricks (matched mix,
  importance weights, CORAL, auxiliary axis attributes learned on synthetic) move recall by ±0.01: kept as rungs, not
  as the answer. Removing the website from the embeddings (INLP) hurts a lot (t2 cross-validation: 0.88 → 0.53): it removes chart information too.
3. **From scratch is not enough** with 500-2,000 images: 0.36-0.58. Transfer learning is the jump.
4. **The LLM is a better reader than judge.** Haiku's zero-shot verdict is weak at a 10% false-alarm rate (0.60) but
  names the right issue often (Hit@2 0.85). Its structured facts (chart type, 3D, two y-axes, does the axis start at
  zero, uneven ticks, pie sums to 100) added to the embeddings give the biggest single gain (+0.05 recall).

## Data versions: does curating the training labels raise the bar?

The test labels are never changed: every version is scored on the same test charts with the original labels.

| version | what changed in the TRAINING data | how |
|---|---|---|
| v1 | nothing (the published labels) | |
| v2 | 3 labels fixed, 2 broken images left out | 72 charts flagged by the models' out-of-fold errors, reviewed by eye (me + 3 agents) |
| v3 | v2 + 57 more labels changed, 24 non-charts left out | 253 charts where Claude Haiku and the label disagree, settled by Claude Sonnet 5.5 ($0.88); 6 of its changes checked by eye (5 right, 1 debatable) |

Recall at 10% false alarms on the test; in brackets the paired difference to v1 with its 95% interval (same charts,
resampled together). Full table with Hit@2: `reports/versions.md`, numbers in `reports/versions.json`.

| model | t1 v1 | t1 v2 − v1 | t1 v3 − v1 | t2 v1 | t2 v2 − v1 | t2 v3 − v1 |
|---|---|---|---|---|---|---|
| frozen SigLIP + CLIP-L + logistic (E14a) | 0.858 | −0.001 [−0.016, +0.011] | **−0.025 [−0.050, −0.005]** | 0.885 | +0.003 [−0.017, +0.027] | −0.064 [−0.141, +0.032] |
| fine-tuned EfficientNetB0, synthetic pretraining | 0.605 | +0.008 [−0.061, +0.078] | (same CNN as v2) | 0.742 | +0.052 [−0.065, +0.177] | (same CNN as v2) |
| embeddings + Haiku facts (E18) | 0.908 | +0.001 [−0.011, +0.015] | **−0.017 [−0.035, −0.000]** | 0.909 | −0.001 [−0.025, +0.021] | −0.013 [−0.095, +0.034] |
| final stack (E19) | 0.915 | +0.003 [−0.006, +0.012] | +0.001 [−0.013, +0.012] | 0.920 | +0.002 [−0.016, +0.025] | −0.007 [−0.049, +0.028] |

**Conclusion: curating the training labels did not raise the bar.**
- **v2** (3 fixes): every difference sits inside its interval. The labels were already good; fixing 3 of 526 changes
  nothing measurable.
- **v3** (57 changes by an LLM reviewer) makes the simple models significantly *worse* on t1. The test labels follow the
  original annotators' standard; moving the training labels toward another annotator's standard (Sonnet's, even
  when it is right on the picture) teaches the model a different task from the one it is scored on. The stack
  absorbs it (other members compensate).
- The small from-scratch CNN swings by −0.30 between two training runs with almost the same labels: that is
  run-to-run noise of a small net trained from random weights, not the effect of curation. A reason to report
  intervals, and to never judge a curation step on one training run.
- What raised the bar was **adding information**, not cleaning labels: better encoders (+0.28 over EfficientNetB0)
  and an LLM's structured reading of the chart (+0.05).

## Pushing the ceiling (pure ML, 2026-11-28)

`chartcheck.next_steps` (E20-E27), paired against the best pure ML before (E15), same test charts. Pure ML only: the
LLM rows stay a comparison.

| step | first split (paper, 2,073 test) | second split (522 test) |
|---|---|---|
| 🔧 **SigLIP so400m fine-tuned** (last 6 of 27 blocks, RunPod 4090, `UNFREEZE=6 MIXED=1`) | 89.7% caught · **+4.0 pts [+1.5, +6.7]** | **92.9%** caught · +4.5 [−1.7, +10.7] |
| 🔎 zoomed views: frozen SigLIP on 4 full-resolution quadrants (`chartcheck.crops`) | +3.1 pts caught [+0.8, +5.2] | −0.8 (noise) |
| 🧑‍🏫 Haiku as teacher (student learns Haiku's facts from the embeddings) | same as E15 | same as E15 |
| 🔍 OCR on the axis (Tesseract) | fails the synthetic check: y ticks found on 55%, truncated axis ROC 0.46 | |
| 🧩 **pure ML stack + everything** (E27) | **90.4%** caught · **+4.7 [+2.5, +7.0]**, top-2 **+2.5 [+0.9, +4.2]** | **93.1%** caught · +4.6 [−0.0, +9.3], top-2 **+3.4 [+1.0, +6.3]** |
| vs the LLM stack (E19) | caught −1.3 (noise), top-2 −5.4 | **equal**: +0.8 [−3.3, +4.5], top-2 −1.1 (noise) |

Against the team's baseline (frozen EfficientNetB0): **57% → 90%** on the paper's split, **70% → 93%** on the second.
Lessons: fine-tuning pays off on a strong encoder (EfficientNet fine-tuned stays at 74%); full fine-tuning of a 400M
model does not fit a 24 GB card, freezing the first 21 blocks does; the student-from-teacher copies what a chart looks like
(chart type, 3D: ROC 0.9-1.0) but not what needs reading the numbers (axis from zero 0.81, uneven ticks 0.66).

## Same data, every model (2026-12-01/02)

Every model trained on the same charts and scored on the same test charts, pixels only (`X_y.md` = inputs, targets,
preprocessing). Recipes: real only · synthetic only (11,997 synthetic charts) · synthetic → real, for the CNN from
scratch, EfficientNetB0 and SigLIP, seeds 42 and 7.

| result | where |
|---|---|
| models × recipes, paired against the website shortcut | `reports/setups.md` (`chartcheck.compare_setups`) |
| learning curve: 526 → 2,077 real charts, the same 510 test charts | `reports/curve.md` (`chartcheck.curve`) |
| averaging trained SigLIPs (4 networks: 91.5% / 94% caught) | `reports/ensemble.md` (`chartcheck.ensemble`) |
| real vs synthetic in embedding space (UMAP 2D/3D, AUC 1.00) + statistics: PCA explained variance, MMD permutation test, KS per PC, the same tests on two halves of the real charts | `reports/domain_gap.{html,png,json}`, `reports/domain_gap_stats.png` (`chartcheck.domain_gap`) |
| deck: data, models, curve, real vs synthetic (map + statistics), conclusion | `slides/chart-check.html` (the earlier combined deck: `slides/same-data.html`) |

**Data for teams:** `chartcheck.build_arrow` writes Hugging Face Arrow datasets with every split ready
(`real/`: track 1, track 2, learning curve · `synth_13855/` · `synth_all/` 57,665 charts); `chartcheck.arrow_to_files`
rebuilds `charts.parquet` + `img/` from them byte for byte, and `runpod/run_arrow_check.sh` retrains EfficientNetB0 and
SigLIP from the Arrow files only (same test numbers). Public labels and splits: `chartcheck.export_public`.

**Notebook:** `notebooks/chart_check_gpu.ipynb` (written by `notebooks/make_gpu_notebook.py`) runs any experiment of
the slides from the Arrow datasets: `MODEL` cnn / efficientnet / siglip, `TRACK` track1 / track2 / curve1026 /
curve1526 / curve2077, `RECIPE` real / synth_only / synth_then_real / mix (`SYNTH_PER_REAL` 0.25, 1, 4, 10…), `SEED`.
Each run saves weights, metrics and per-chart test predictions; the last cell compares and averages runs.
Needs a 24 GB GPU for SigLIP (an L4); a Tesla P4 is too old for TensorFlow 2.21.

## How to run

```bash
uv sync
make data        # real images (Wayback fallback) + synthetic sample → data/
make prepare     # standardise images, near-duplicate groups, splits → data/charts.parquet
make gpu-embed   # RunPod: EfficientNetB0/B3, CLIP B/32 + L/14-336, SigLIP → data/emb/ (pull with make pull RUN=…)
make gpu-finetune  # RunPod: fine-tuned CNNs (PRESET, SIZE, BALANCE, VARIANTS, CURATED env vars) → data/ft*/
runpod/run_siglip.sh  # SigLIP so400m fine-tuned (t2; run_siglip_t1.sh for t1) → data/ft_next/
uv run python -m chartcheck.next_steps                # E20-E27 → reports/next_steps.json
uv run python -m chartcheck.vlm                       # Claude Haiku reads every real chart (~$0.75)
uv run python -m chartcheck.curate                    # dataset v2 from data/curation/
uv run python -m chartcheck.review_llm                # Sonnet settles Haiku-vs-label disagreements (~$0.90)
uv run python -m chartcheck.curate --version v3       # dataset v3
DATA_VERSION=v1 uv run python -m chartcheck.ladder    # every rung, CV + test → reports/ladder_v1.json
DATA_VERSION=v2 FT_DIR=data/ft_v2 uv run python -m chartcheck.ladder
DATA_VERSION=v3 FT_DIR=data/ft_v2 uv run python -m chartcheck.ladder
uv run python -m chartcheck.compare > reports/versions.md   # versions, paired, same test charts (+ versions.json)
make api / make app / make test                       # the add-on: /check endpoint + Streamlit + Grad-CAM
```

The add-on serves the **fine-tuned EfficientNetB0** (`models/serving.json` → `models/cnn_effb0_synth_t1.keras`, from
the RunPod run, thresholds from CV), not the final stack: Grad-CAM needs a CNN, and the stack needs Haiku and two
large encoders per request. Serving the stack (encoders + one Haiku call, ~$0.0003 per chart) is the next step.

The Anthropic key comes from the shell (`ANTHROPIC_API_KEY`), never from a file in this folder. RunPod pods
self-terminate and are watched with a deadline (`runpod/launch.py watch`).

## Files

| path | what |
|---|---|
| `get_data.py` | download real + synthetic charts |
| `chartcheck/ml_logic/data.py` | standardise (pad square, 448 px JPEG), pHash groups, t1/t2 splits and folds |
| `chartcheck/ml_logic/metrics.py` | recall at 10% false alarms, Hit@k, inside-website ROC, bootstrap and paired intervals |
| `chartcheck/gpu/{embed,finetune}.py` | RunPod jobs (Keras 3 / KerasHub, torch backend) |
| `chartcheck/vlm.py` | Haiku 5.5 chart reader, structured output, cached in `data/vlm/haiku.jsonl` |
| `chartcheck/curate.py`, `review_llm.py` | data versions v2 / v3 (`data/curation*/review_*.csv`) |
| `chartcheck/ladder.py` | the experiment ladder E0-E19 |
| `chartcheck/compare.py` | data versions compared on identical test charts |
| `chartcheck/api/fast.py`, `app.py`, `ml_logic/explain.py` | API, Streamlit app, Grad-CAM |
