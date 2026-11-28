# Chart Check: team plan (1 week + Monday)

Goal: given a chart image, say whether its design is misleading and which issues it has. Graded on the modelling:
a clear baseline, models that beat it on test data you never tuned on, and an honest story of what helped.

## What this starter gives you

- `get_data.py`: downloads the Misviz real charts (with a Wayback fallback for dead links) and a synthetic sample.
- `chartcheck/ml_logic/data.py`: standardises every image the same way (pad to a square, 448 px, one JPEG quality, so
  file format can't give away the website), groups near-duplicates, builds two splits:
  - **t1**: the paper's split. Train on dev + val (526 real charts), test on the official test (2,077). Comparable
    with the paper.
  - **t2**: all real charts re-split. Sealed test of 522, training pool of ~2,080.
- `chartcheck/ml_logic/metrics.py`: the metrics below, bootstrap intervals and paired comparisons.
- `chartcheck/baseline.py`: the dummy, scored. `ml_logic/model.py`: empty functions to fill.

```bash
uv sync && uv run python get_data.py && uv run python -m chartcheck.ml_logic.data && uv run python -m chartcheck.baseline
```

## Metrics (report these, every day)

- **Recall at 10% false alarms** (main): threshold set so 1 clean chart in 10 gets a warning; share of misleading
  charts caught.
- **Hit@2**: on misleading charts, is a true issue among your top 2 labels?
- **ROC inside one website** (reddit): the honest check. 4 websites hold 98% of the charts and tumblr is 100%
  misleading: a model can score well by recognising the website. Inside reddit the website tells nothing.
- Per-label PR-AUC for the 4 labels with enough examples: misrepresentation, 3D, truncated axis, inappropriate pie.
- Macro-F1 only to compare with the paper.

**Always beat two baselines**: the dummy and a "website only" model (one-hot of the website, no image). If you don't
beat website-only inside reddit, your model reads URLs, not charts.

## Rules

- Choices (encoder, threshold, loss, which model wins) are made with **grouped 5-fold CV** on the training charts
  (near-duplicates stay in one fold). The test set is scored **once**, at the end.
- If you clean or relabel data, make a **new dataset version** (v2) next to v1: never edit v1. Test labels never change.
- Every result goes to `reports/*.json`; numbers in slides come from those files.

## Days

| day | what | done when |
|---|---|---|
| Mon | data + splits + dummy; Colab GPU ready | dummy and website-only scored on CV |
| Tue | embedding bank: EfficientNetB0 (slides' baseline), CLIP, SigLIP if you can; logistic per label | one row per encoder in the CV table |
| **Wed** | **first trained models, grouped CV**; weighted vs standard loss | best encoder chosen on CV, inside-reddit ROC reported |
| Thu | fine-tune EfficientNetB0 (synthetic first, then real); synthetic tricks (matched mix, importance weights) | CNN row + synthetic rows; keep only what CV says helps |
| Fri | data version v2 (review the charts your model gets most wrong); refit; test once | v1 vs v2 on the same test charts, paired intervals |
| (Mon) | API + app + Grad-CAM; pitch | demo works on a chart from the news |

Stretch (if the core is done): ask an LLM with vision (e.g. Claude Haiku, ~$0.75 for all real charts) for **facts**
about each chart (chart type, 3D, does the y-axis start at zero, two y-axes, uneven ticks, pie sums to 100) and use
them as **extra features** next to the embeddings. In our tests the facts helped much more than the LLM's own verdict.

## Roles (4 people)

data + evaluation (splits, metrics, baselines, the final test run) · models (embeddings, heads, fine-tuning) ·
explanation (Grad-CAM, per-label analysis, the honesty views: inside website, without tumblr, per chart type) ·
API + app.

## Traps we already hit

- Random splits leak near-duplicates (the same chart reposted on reddit and imgur): use the groups.
- From scratch is weak with ~500-2,000 charts. Transfer learning is the jump.
- Synthetic charts help much less than you'd hope; real charts matter most.
- Removing the website from the embeddings (INLP and friends) removes chart information too.
- No horizontal flips or rotations as augmentation: they change what an axis means.
- The images are not ours: academic use only, don't publish them.
