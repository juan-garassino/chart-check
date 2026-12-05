# Chart Check: X, y and preprocessing

## X: the pixels, nothing else
One chart image. No website, no chart type, no boxes as inputs: in use, someone uploads an image and nothing else
exists. (The website is used only for the "website only" baseline, the bar a pixel model must clear.)

## y: 13 yes/no answers per chart
- `misleading`: 1 if the chart has any of the 12 issues
- the 12 issues (multi-label: 84% of misleading charts have 1 issue, 15% have 2): misrepresentation, 3d,
  truncated axis, inappropriate use of pie chart, inconsistent tick intervals, dual axis, inconsistent binning size,
  discretized continuous variable, inappropriate use of line chart, inappropriate item order, inverted axis,
  inappropriate axis range

Output: 13 sigmoids, loss = binary cross-entropy summed over the 13.

## Data and splits
| | training | test |
|---|---|---|
| track 1 (the paper's split) | 526 real charts (dev + val) | 2,073 real charts (official test) |
| track 2 (more real data) | 2,077 real charts | 522 real charts (sealed, from the official test) |
| synthetic (Misviz-synth) | 11,997 charts (+ 1,858 for validation) | never |

Near-duplicates (perceptual hash, ≤ 6 bits apart) always stay in the same part and the same fold. Test charts are
never used for any choice.

**Does adding real charts help?** (learning curve) One test for every point: the 510 charts in both tests, minus
near-duplicates of any training chart. Training: the paper's 526 charts ("just drop the moved ones"), then + 500,
+ 1,000, + all 1,551 charts that track 2 moved out of the paper's test ("add them").

## Preprocessing: the same for every model
1. **Once, for every image** (`ml_logic/data.py`): RGB, transparency → white, padded to a white square (never
   cropped: cropping can cut an axis), 448 × 448, JPEG quality 90. Every website's images look the same afterwards,
   so file type, size and compression can't reveal the website.
2. **Per model, only what its pretrained weights expect:**

| model | input size | pixel scale | pretrained on |
|---|---|---|---|
| CNN from scratch | 224 | ÷ 255 → [0, 1] | nothing (random start) |
| EfficientNetB0 | 224 | ImageNet mean / std | ImageNet |
| SigLIP so400m (image tower) | 384 | → [−1, 1] | Google's web image–text pairs |

3. **Augmentation: only on synthetic charts** (they look too clean): JPEG quality 30–95, brightness ± 20,
   contrast × 0.8–1.2, shrink to 60–100 % and back (blur). Never flips or rotations: a flipped axis is an
   "inverted axis". Real charts: no augmentation.

## Training recipes (the same for every model)
- **real only**: the track's real training charts
- **synthetic only**: all synthetic training charts, no real chart (the paper's protocol)
- **synthetic → real**: the synthetic-only network, then trained further on the real training charts

On synthetic charts every model also learns 4 axis facts the generator knows (y starts above 0, inverted, uneven
ticks, two y axes) as extra outputs; on real charts their weight is 0.

## Metrics (test charts only)
- **caught at 10% false warnings**: the threshold that warns on 1 in 10 clean charts; % of misleading charts caught
- **Hit@2**: on misleading charts, is a true issue among the 2 named? (the dummy already gets ~63%)
- per issue: PR-AUC. Every comparison: the same test charts, paired 95% interval, 2 seeds
