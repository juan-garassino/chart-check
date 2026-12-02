# Like for like: every model, the same data (pixels only)

Test charts only. Cells: **caught** at 10% false warnings · **Hit@2** (one of the 2 named issues is right),
mean of seeds 42 and 7 (fewer seeds are marked). Changes: paired 95% interval per seed; ✅ / 🔻 only when both
seeds agree, ➖ otherwise. Recipes: real only · synthetic only (11,997 synthetic charts, no real one) · synthetic → real.

## Track 1 (526 real training / 2,073 test charts)

| model | real only | synthetic only | synthetic → real |
|---|---|---|---|
| baseline: dummy | 0.0% · 63.1% | | |
| baseline: website only | 75.8% · 69.2% | | |
| CNN from scratch | 33.5% · 49.0% | 10.3% · 18.6% | 38.6% · 49.5% |
| EfficientNetB0 | 65.1% · 73.3% | 6.1% · 36.8% | 61.5% · 74.5% |
| EfficientNetB0 + OCR text (attention) | 65.5% · 73.2% | 11.2% · 37.3% | 68.9% · 73.7% |
| SigLIP | 88.6% · 81.6% | 21.5% · 50.1% | 87.3% · 84.6% |
| SigLIP + OCR text (attention) | 88.6% · 80.9% | 18.4% · 56.2% | 86.9% · 82.9% |

Against the baselines (difference in points):

| model | recipe | vs website: caught | vs website: Hit@2 | vs dummy: Hit@2 |
|---|---|---|---|---|
| CNN from scratch | real only | -43.0 🔻 | -20.3 🔻 | -14.2 🔻 |
| CNN from scratch | synthetic only | -65.4 🔻 | -50.5 🔻 | -44.4 🔻 |
| CNN from scratch | synthetic → real | -37.2 🔻 | -19.6 🔻 | -13.5 🔻 |
| EfficientNetB0 | real only | -10.2 🔻 | +4.3 ✅ | +10.3 ✅ |
| EfficientNetB0 | synthetic only | -69.6 🔻 | -32.3 🔻 | -26.2 🔻 |
| EfficientNetB0 | synthetic → real | -14.2 🔻 | +5.3 ✅ | +11.4 ✅ |
| EfficientNetB0 + OCR text (attention) | real only | -10.0 🔻 | +4.1 ✅ | +10.2 ✅ |
| EfficientNetB0 + OCR text (attention) | synthetic only | -64.5 🔻 | -31.8 🔻 | -25.7 🔻 |
| EfficientNetB0 + OCR text (attention) | synthetic → real | -7.4 🔻 | +4.7 ✅ | +10.7 ✅ |
| SigLIP | real only | +13.0 ✅ | +12.5 ✅ | +18.6 ✅ |
| SigLIP | synthetic only | -54.5 🔻 | -19.0 🔻 | -12.9 🔻 |
| SigLIP | synthetic → real | +11.2 ✅ | +15.5 ✅ | +21.6 ✅ |
| SigLIP + OCR text (attention) | real only | +12.7 ✅ | +11.8 ✅ | +17.9 ✅ |
| SigLIP + OCR text (attention) | synthetic only | -57.1 🔻 | -13.0 ➖ | -6.9 ➖ |
| SigLIP + OCR text (attention) | synthetic → real | +11.1 ✅ | +13.8 ✅ | +19.8 ✅ |

Changes (paired, difference in points):

| change | caught | Hit@2 |
|---|---|---|
| CNN from scratch: synthetic only vs real only | -22.5 🔻 | -30.2 🔻 |
| CNN from scratch: synthetic → real vs real only | +5.8 ➖ | +0.6 ➖ |
| EfficientNetB0: synthetic only vs real only | -59.3 🔻 | -36.5 🔻 |
| EfficientNetB0: synthetic → real vs real only | -4.0 ➖ | +1.1 ➖ |
| EfficientNetB0 + OCR text (attention): synthetic only vs real only | -54.5 🔻 | -35.9 🔻 |
| EfficientNetB0 + OCR text (attention): synthetic → real vs real only | +2.6 ➖ | +0.6 ➖ |
| SigLIP: synthetic only vs real only | -67.4 🔻 | -31.5 🔻 |
| SigLIP: synthetic → real vs real only | -1.8 ➖ | +3.0 ✅ |
| SigLIP + OCR text (attention): synthetic only vs real only | -69.8 🔻 | -24.7 🔻 |
| SigLIP + OCR text (attention): synthetic → real vs real only | -1.6 ➖ | +2.0 ➖ |
| EfficientNetB0: + OCR text vs image only (real only) | +0.2 ➖ | -0.2 ➖ |
| EfficientNetB0: + OCR text vs image only (synthetic only) | +5.0 ➖ | +0.5 ➖ |
| EfficientNetB0: + OCR text vs image only (synthetic → real) | +6.8 ✅ | -0.7 ➖ |
| SigLIP: + OCR text vs image only (real only) | -0.2 ➖ | -0.7 ➖ |
| SigLIP: + OCR text vs image only (synthetic only) | -2.6 ➖ | +6.1 ✅ |
| SigLIP: + OCR text vs image only (synthetic → real) | -0.1 ➖ | -1.8 ➖ |
| EfficientNetB0 vs CNN from scratch (real only) | +32.8 ✅ | +24.5 ✅ |
| EfficientNetB0 vs CNN from scratch (synthetic only) | -4.1 ➖ | +18.2 ✅ |
| EfficientNetB0 vs CNN from scratch (synthetic → real) | +22.9 ✅ | +24.9 ✅ |
| SigLIP vs EfficientNetB0 (real only) | +23.2 ✅ | +8.2 ✅ |
| SigLIP vs EfficientNetB0 (synthetic only) | +15.1 ✅ | +13.3 ✅ |
| SigLIP vs EfficientNetB0 (synthetic → real) | +25.4 ✅ | +10.2 ✅ |

Per issue (PR-AUC, mean of seeds):

| model | recipe | truncated axis | inconsistent tick intervals | inverted axis | inappropriate item order | 3d | misrepresentation |
|---|---|---|---|---|---|---|---|
| CNN from scratch | real only | 0.09 | 0.05 | 0.04 | 0.02 | 0.18 | 0.49 |
| CNN from scratch | synthetic → real | 0.12 | 0.08 | 0.02 | 0.02 | 0.25 | 0.57 |
| EfficientNetB0 | real only | 0.16 | 0.09 | 0.02 | 0.02 | 0.51 | 0.72 |
| EfficientNetB0 | synthetic → real | 0.21 | 0.10 | 0.07 | 0.02 | 0.52 | 0.69 |
| EfficientNetB0 + OCR text (attention) | real only | 0.17 | 0.08 | 0.03 | 0.02 | 0.52 | 0.70 |
| EfficientNetB0 + OCR text (attention) | synthetic → real | 0.24 | 0.09 | 0.10 | 0.02 | 0.52 | 0.67 |
| SigLIP | real only | 0.36 | 0.27 | 0.03 | 0.05 | 0.90 | 0.83 |
| SigLIP | synthetic → real | 0.44 | 0.30 | 0.10 | 0.05 | 0.91 | 0.84 |
| SigLIP + OCR text (attention) | real only | 0.38 | 0.22 | 0.03 | 0.05 | 0.91 | 0.81 |
| SigLIP + OCR text (attention) | synthetic → real | 0.39 | 0.29 | 0.09 | 0.03 | 0.91 | 0.85 |

The earlier ladder (reports/ladder_v1.json, one run each) against the baselines:

| rung | caught | vs website: caught | Hit@2 | vs website: Hit@2 | vs dummy: Hit@2 |
|---|---|---|---|---|---|
| E8 fine-tuned small CNN from scratch, real charts only | 36.1% | -39.7 🔻 (1 seed) | 46.0% | -23.3 🔻 (1 seed) | -17.2 🔻 (1 seed) |
| E8 fine-tuned small CNN from scratch, synthetic pretraining | 43.4% | -32.8 🔻 (1 seed) | 39.4% | -29.6 🔻 (1 seed) | -23.5 🔻 (1 seed) |
| E1 real only: effb0 | 57.4% | -18.8 🔻 (1 seed) | 74.1% | +5.1 ✅ (1 seed) | +11.1 ✅ (1 seed) |
| E1 real only: siglip_so400m + clip_l336 | 85.8% | +10.1 ✅ (1 seed) | 77.3% | +8.2 ✅ (1 seed) | +14.3 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB0, synthetic pretraining, website-balanced | 50.1% | -25.5 🔻 (1 seed) | 66.8% | -2.2 ➖ (1 seed) | +3.8 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB3 300 px, synthetic pretraining, website-balanced | 57.2% | -18.6 🔻 (1 seed) | 67.6% | -1.4 ➖ (1 seed) | +4.6 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB0, ImageNet start | 56.8% | -18.5 🔻 (1 seed) | 68.8% | -0.3 ➖ (1 seed) | +5.7 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB0, synthetic pretraining | 60.5% | -14.7 🔻 (1 seed) | 73.5% | +4.4 ✅ (1 seed) | +10.5 ✅ (1 seed) |
| E14a curated labels (near-duplicates merged) | 85.8% | +10.1 ✅ (1 seed) | 77.3% | +8.2 ✅ (1 seed) | +14.3 ✅ (1 seed) |
| E14b curated labels + likely mislabelled left out | 84.7% | +8.8 ✅ (1 seed) | 77.4% | +8.3 ✅ (1 seed) | +14.4 ✅ (1 seed) |
| E17 LLM zero-shot (Claude Haiku 5.5, no training) | 60.1% | -16.7 🔻 (1 seed) | 84.6% | +15.4 ✅ (1 seed) | +21.5 ✅ (1 seed) |
| E18 image embedding + LLM chart facts | 90.8% | +14.9 ✅ (1 seed) | 86.5% | +17.4 ✅ (1 seed) | +23.5 ✅ (1 seed) |
| E15 stacked: E14b | E8 | 85.6% | +9.7 ✅ (1 seed) | 80.9% | +11.9 ✅ (1 seed) | +17.9 ✅ (1 seed) |
| E19 stacked with the LLM: E14b | E8 | E17 | E18 | 91.5% | +15.7 ✅ (1 seed) | 88.8% | +19.8 ✅ (1 seed) | +25.9 ✅ (1 seed) |

## Track 2 (2,077 real training / 522 test charts)

| model | real only | synthetic only | synthetic → real |
|---|---|---|---|
| baseline: dummy | 0.0% · 62.6% | | |
| baseline: website only | 76.4% · 69.5% | | |
| CNN from scratch | 46.2% · 52.6% | 8.0% · 16.5% | 44.6% · 59.2% |
| EfficientNetB0 | 74.3% · 77.9% | 5.4% · 35.6% | 76.6% · 78.2% |
| EfficientNetB0 + OCR text (attention) | 76.9% · 78.6% | 8.5% · 38.5% | 74.2% · 78.3% |
| SigLIP | 91.5% · 83.7% | 21.4% · 51.8% | 92.4% · 88.7% |
| SigLIP + OCR text (attention) | 92.6% · 85.9% | 20.1% · 57.3% | 93.0% · 87.9% |

Against the baselines (difference in points):

| model | recipe | vs website: caught | vs website: Hit@2 | vs dummy: Hit@2 |
|---|---|---|---|---|
| CNN from scratch | real only | -29.0 🔻 | -16.9 🔻 | -10.0 🔻 |
| CNN from scratch | synthetic only | -68.3 🔻 | -53.1 🔻 | -46.3 🔻 |
| CNN from scratch | synthetic → real | -31.8 🔻 | -10.4 🔻 | -3.5 ➖ |
| EfficientNetB0 | real only | -1.4 ➖ | +8.3 ✅ | +15.2 ✅ |
| EfficientNetB0 | synthetic only | -71.1 🔻 | -34.0 🔻 | -27.1 🔻 |
| EfficientNetB0 | synthetic → real | -1.4 ➖ | +8.6 ✅ | +15.4 ✅ |
| EfficientNetB0 + OCR text (attention) | real only | +0.7 ➖ | +8.9 ✅ | +15.8 ✅ |
| EfficientNetB0 + OCR text (attention) | synthetic only | -67.1 🔻 | -31.2 🔻 | -24.4 🔻 |
| EfficientNetB0 + OCR text (attention) | synthetic → real | -1.2 ➖ | +8.8 ✅ | +15.7 ✅ |
| SigLIP | real only | +15.4 ✅ | +14.0 ✅ | +20.9 ✅ |
| SigLIP | synthetic only | -56.0 🔻 | -17.7 🔻 | -10.9 ➖ |
| SigLIP | synthetic → real | +16.4 ✅ | +19.2 ✅ | +26.1 ✅ |
| SigLIP + OCR text (attention) | real only | +16.2 ✅ | +16.2 ✅ | +23.1 ✅ |
| SigLIP + OCR text (attention) | synthetic only | -55.3 🔻 | -12.2 ➖ | -5.3 ➖ |
| SigLIP + OCR text (attention) | synthetic → real | +16.6 ✅ | +18.4 ✅ | +25.2 ✅ |

Changes (paired, difference in points):

| change | caught | Hit@2 |
|---|---|---|
| CNN from scratch: synthetic only vs real only | -39.4 🔻 | -36.2 🔻 |
| CNN from scratch: synthetic → real vs real only | -2.8 ➖ | +6.5 ➖ |
| EfficientNetB0: synthetic only vs real only | -69.7 🔻 | -42.3 🔻 |
| EfficientNetB0: synthetic → real vs real only | -0.0 ➖ | +0.3 ➖ |
| EfficientNetB0 + OCR text (attention): synthetic only vs real only | -67.7 🔻 | -40.2 🔻 |
| EfficientNetB0 + OCR text (attention): synthetic → real vs real only | -1.9 ➖ | -0.2 ➖ |
| SigLIP: synthetic only vs real only | -71.4 🔻 | -31.8 🔻 |
| SigLIP: synthetic → real vs real only | +1.0 ➖ | +5.2 ✅ |
| SigLIP + OCR text (attention): synthetic only vs real only | -71.5 🔻 | -28.4 🔻 |
| SigLIP + OCR text (attention): synthetic → real vs real only | +0.3 ➖ | +2.1 ➖ |
| EfficientNetB0: + OCR text vs image only (real only) | +2.0 ➖ | +0.6 ➖ |
| EfficientNetB0: + OCR text vs image only (synthetic only) | +4.0 ➖ | +2.8 ➖ |
| EfficientNetB0: + OCR text vs image only (synthetic → real) | +0.2 ➖ | +0.2 ➖ |
| SigLIP: + OCR text vs image only (real only) | +0.9 ➖ | +2.2 ➖ |
| SigLIP: + OCR text vs image only (synthetic only) | +0.7 ➖ | +5.5 ✅ |
| SigLIP: + OCR text vs image only (synthetic → real) | +0.2 ➖ | -0.8 ➖ |
| EfficientNetB0 vs CNN from scratch (real only) | +27.6 ✅ | +25.2 ✅ |
| EfficientNetB0 vs CNN from scratch (synthetic only) | -2.8 ➖ | +19.1 ✅ |
| EfficientNetB0 vs CNN from scratch (synthetic → real) | +30.4 ✅ | +18.9 ✅ |
| SigLIP vs EfficientNetB0 (real only) | +16.7 ✅ | +5.7 ➖ |
| SigLIP vs EfficientNetB0 (synthetic only) | +15.1 ✅ | +16.3 ✅ |
| SigLIP vs EfficientNetB0 (synthetic → real) | +17.7 ✅ | +10.6 ✅ |

Per issue (PR-AUC, mean of seeds):

| model | recipe | truncated axis | inconsistent tick intervals | inverted axis | inappropriate item order | 3d | misrepresentation |
|---|---|---|---|---|---|---|---|
| CNN from scratch | real only | 0.23 | 0.09 | 0.01 | 0.03 | 0.35 | 0.61 |
| CNN from scratch | synthetic → real | 0.27 | 0.15 | 0.02 | 0.03 | 0.53 | 0.67 |
| EfficientNetB0 | real only | 0.36 | 0.15 | 0.13 | 0.12 | 0.78 | 0.75 |
| EfficientNetB0 | synthetic → real | 0.38 | 0.15 | 0.16 | 0.07 | 0.71 | 0.77 |
| EfficientNetB0 + OCR text (attention) | real only | 0.36 | 0.16 | 0.12 | 0.06 | 0.78 | 0.76 |
| EfficientNetB0 + OCR text (attention) | synthetic → real | 0.46 | 0.16 | 0.06 | 0.04 | 0.71 | 0.77 |
| SigLIP | real only | 0.48 | 0.39 | 0.09 | 0.08 | 0.92 | 0.88 |
| SigLIP | synthetic → real | 0.50 | 0.43 | 0.21 | 0.21 | 0.90 | 0.88 |
| SigLIP + OCR text (attention) | real only | 0.47 | 0.37 | 0.23 | 0.19 | 0.88 | 0.87 |
| SigLIP + OCR text (attention) | synthetic → real | 0.54 | 0.43 | 0.10 | 0.17 | 0.91 | 0.89 |

The earlier ladder (reports/ladder_v1.json, one run each) against the baselines:

| rung | caught | vs website: caught | Hit@2 | vs website: Hit@2 | vs dummy: Hit@2 |
|---|---|---|---|---|---|
| E8 fine-tuned small CNN from scratch, real charts only | 58.2% | -20.3 🔻 (1 seed) | 62.6% | -7.1 🔻 (1 seed) | -0.2 ➖ (1 seed) |
| E8 fine-tuned small CNN from scratch, synthetic pretraining | 53.6% | -22.8 🔻 (1 seed) | 58.0% | -11.5 🔻 (1 seed) | -4.6 ➖ (1 seed) |
| E1 real only: effb0 | 70.1% | -6.0 ➖ (1 seed) | 77.2% | +7.6 ✅ (1 seed) | +14.5 ✅ (1 seed) |
| E1 real only: siglip_so400m + clip_l336 | 87.9% | +11.2 ✅ (1 seed) | 82.7% | +13.2 ✅ (1 seed) | +20.1 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB0, synthetic pretraining, website-balanced | 69.0% | -5.1 ➖ (1 seed) | 72.5% | +3.1 ➖ (1 seed) | +10.0 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB3 300 px, synthetic pretraining, website-balanced | 71.7% | -6.2 ➖ (1 seed) | 78.0% | +8.6 ✅ (1 seed) | +15.5 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB0, ImageNet start | 76.9% | +0.3 ➖ (1 seed) | 77.7% | +8.2 ✅ (1 seed) | +15.1 ✅ (1 seed) |
| E8 fine-tuned EfficientNetB0, synthetic pretraining | 74.2% | -3.0 ➖ (1 seed) | 77.7% | +8.2 ✅ (1 seed) | +15.1 ✅ (1 seed) |
| E14a curated labels (near-duplicates merged) | 88.5% | +11.5 ✅ (1 seed) | 82.7% | +13.2 ✅ (1 seed) | +20.1 ✅ (1 seed) |
| E14b curated labels + likely mislabelled left out | 86.5% | +10.7 ✅ (1 seed) | 82.4% | +13.0 ✅ (1 seed) | +19.9 ✅ (1 seed) |
| E17 LLM zero-shot (Claude Haiku 5.5, no training) | 56.0% | -26.6 🔻 (1 seed) | 84.6% | +15.1 ✅ (1 seed) | +22.0 ✅ (1 seed) |
| E18 image embedding + LLM chart facts | 90.9% | +15.6 ✅ (1 seed) | 89.8% | +20.3 ✅ (1 seed) | +27.2 ✅ (1 seed) |
| E15 stacked: E14b | E8 | 88.5% | +12.0 ✅ (1 seed) | 86.8% | +17.3 ✅ (1 seed) | +24.2 ✅ (1 seed) |
| E19 stacked with the LLM: E14b | E8 | E17 | E18 | 92.0% | +15.7 ✅ (1 seed) | 91.5% | +21.9 ✅ (1 seed) | +28.7 ✅ (1 seed) |
