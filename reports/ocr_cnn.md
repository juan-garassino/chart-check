# Does reading the text help the network?

Test charts only. Caught = misleading charts flagged at 10% false warnings; Hit@2 = one of the 2 named issues
is right; per issue: PR-AUC. Paired 95% interval of the difference (300 resamples): ✅ above 0, 🔻 below, ➖ noise.

## Track 1 (526 training / 2073 test charts)

| model | caught | Hit@2 | truncated axis | inconsistent tick intervals | inverted axis | inappropriate item order | inappropriate use of pie chart | dual axis | 3d | misrepresentation |
|---|---|---|---|---|---|---|---|---|---|---|
| EfficientNetB0 image only, seed 42 | 63.1% | 73.7% | 0.15 | 0.09 | 0.01 | 0.02 | 0.22 | 0.07 | 0.45 | 0.72 |
| EfficientNetB0 image only, seed 7 | 67.2% | 73.0% | 0.18 | 0.09 | 0.03 | 0.02 | 0.24 | 0.09 | 0.56 | 0.72 |
| EfficientNetB0 + 12 OCR rule features, seed 42 | 64.4% | 74.6% | 0.16 | 0.08 | 0.02 | 0.01 | 0.23 | 0.06 | 0.44 | 0.70 |
| EfficientNetB0 + 12 OCR rule features, seed 7 | 66.8% | 75.1% | 0.17 | 0.09 | 0.02 | 0.02 | 0.27 | 0.11 | 0.50 | 0.71 |
| EfficientNetB0 + OCR box set, seed 42 | 66.1% | 74.4% | 0.18 | 0.06 | 0.02 | 0.02 | 0.21 | 0.07 | 0.46 | 0.70 |
| EfficientNetB0 + OCR box set, seed 7 | 63.7% | 74.6% | 0.14 | 0.09 | 0.02 | 0.02 | 0.19 | 0.05 | 0.49 | 0.71 |
| EfficientNetB0 + OCR boxes with text, attention, seed 42 | 65.7% | 71.8% | 0.15 | 0.07 | 0.02 | 0.02 | 0.21 | 0.09 | 0.55 | 0.72 |
| EfficientNetB0 + OCR boxes with text, attention, seed 7 | 65.3% | 74.7% | 0.19 | 0.10 | 0.04 | 0.02 | 0.19 | 0.08 | 0.49 | 0.68 |
| EfficientNetB0 synthetic-pretrained, image only | 60.3% | 73.8% | 0.26 | 0.12 | 0.06 | 0.01 | 0.28 | 0.24 | 0.54 | 0.69 |
| EfficientNetB0 synthetic-pretrained + OCR box set + axis head | 62.1% | 74.7% | 0.22 | 0.12 | 0.03 | 0.03 | 0.28 | 0.25 | 0.59 | 0.70 |
| EfficientNetB0 synthetic-pretrained + OCR boxes with text, attention + axis head | 69.3% | 76.0% | 0.25 | 0.10 | 0.03 | 0.02 | 0.26 | 0.21 | 0.63 | 0.70 |
| SigLIP fine-tuned, image only | 89.7% | 81.0% | 0.37 | 0.28 | 0.02 | 0.04 | 0.43 | 0.23 | 0.91 | 0.83 |
| SigLIP fine-tuned + 12 OCR rule features | 88.8% | 80.3% | 0.33 | 0.29 | 0.02 | 0.08 | 0.37 | 0.27 | 0.89 | 0.83 |
| SigLIP fine-tuned + OCR box set | 85.8% | 83.3% | 0.42 | 0.24 | 0.03 | 0.03 | 0.39 | 0.30 | 0.91 | 0.82 |
| SigLIP fine-tuned + OCR boxes with text, attention | 89.3% | 81.2% | 0.41 | 0.27 | 0.03 | 0.08 | 0.37 | 0.27 | 0.92 | 0.81 |

| change | caught | Hit@2 |
|---|---|---|
| EfficientNetB0 image only, seed 42 vs EfficientNetB0 image only, seed 7 | -4.9 [-8.5, -1.0] 🔻 | +0.6 [-1.1, +2.5] ➖ |
| EfficientNetB0 + 12 OCR rule features, seed 42 vs EfficientNetB0 image only, seed 42 | +1.7 [-2.1, +5.7] ➖ | +0.9 [-0.8, +2.4] ➖ |
| EfficientNetB0 + 12 OCR rule features, seed 7 vs EfficientNetB0 image only, seed 7 | -1.9 [-7.0, +2.0] ➖ | +2.0 [+0.2, +3.8] ✅ |
| EfficientNetB0 + OCR box set, seed 42 vs EfficientNetB0 image only, seed 42 | +3.5 [-0.3, +8.2] ➖ | +0.8 [-0.8, +2.4] ➖ |
| EfficientNetB0 + OCR box set, seed 7 vs EfficientNetB0 image only, seed 7 | -4.3 [-8.4, -0.3] 🔻 | +1.5 [-0.2, +3.3] ➖ |
| EfficientNetB0 + OCR boxes with text, attention, seed 42 vs EfficientNetB0 image only, seed 42 | +2.9 [-1.4, +7.8] ➖ | -1.9 [-3.7, -0.2] 🔻 |
| EfficientNetB0 + OCR boxes with text, attention, seed 7 vs EfficientNetB0 image only, seed 7 | -2.6 [-6.5, +1.1] ➖ | +1.5 [-0.4, +3.4] ➖ |
| EfficientNetB0 synthetic-pretrained + OCR box set + axis head vs EfficientNetB0 synthetic-pretrained, image only | +1.7 [-4.3, +8.2] ➖ | +0.9 [-1.4, +3.0] ➖ |
| EfficientNetB0 synthetic-pretrained + OCR boxes with text, attention + axis head vs EfficientNetB0 synthetic-pretrained, image only | +8.8 [+3.2, +14.2] ✅ | +2.3 [+0.3, +4.5] ✅ |
| SigLIP fine-tuned + 12 OCR rule features vs SigLIP fine-tuned, image only | -0.7 [-2.3, +1.1] ➖ | -0.6 [-2.7, +1.3] ➖ |
| SigLIP fine-tuned + OCR box set vs SigLIP fine-tuned, image only | -3.7 [-6.6, -1.2] 🔻 | +2.3 [+0.6, +4.1] ✅ |
| SigLIP fine-tuned + OCR boxes with text, attention vs SigLIP fine-tuned, image only | -0.1 [-1.9, +1.6] ➖ | +0.2 [-1.5, +2.1] ➖ |

## Track 2 (2077 training / 522 test charts)

| model | caught | Hit@2 | truncated axis | inconsistent tick intervals | inverted axis | inappropriate item order | inappropriate use of pie chart | dual axis | 3d | misrepresentation |
|---|---|---|---|---|---|---|---|---|---|---|
| EfficientNetB0 image only, seed 42 | 73.1% | 77.2% | 0.34 | 0.18 | 0.12 | 0.06 | 0.32 | 0.32 | 0.77 | 0.75 |
| EfficientNetB0 image only, seed 7 | 75.5% | 78.6% | 0.38 | 0.13 | 0.14 | 0.17 | 0.31 | 0.34 | 0.78 | 0.75 |
| EfficientNetB0 + 12 OCR rule features, seed 42 | 76.6% | 78.3% | 0.33 | 0.15 | 0.04 | 0.05 | 0.31 | 0.22 | 0.78 | 0.76 |
| EfficientNetB0 + 12 OCR rule features, seed 7 | 74.5% | 78.6% | 0.37 | 0.16 | 0.08 | 0.11 | 0.38 | 0.35 | 0.77 | 0.76 |
| EfficientNetB0 + OCR box set, seed 42 | 75.5% | 76.1% | 0.34 | 0.19 | 0.09 | 0.09 | 0.34 | 0.22 | 0.74 | 0.74 |
| EfficientNetB0 + OCR box set, seed 7 | 75.5% | 78.8% | 0.27 | 0.22 | 0.05 | 0.06 | 0.34 | 0.24 | 0.77 | 0.78 |
| EfficientNetB0 + OCR boxes with text, attention, seed 42 | 75.0% | 78.0% | 0.34 | 0.13 | 0.12 | 0.09 | 0.34 | 0.25 | 0.78 | 0.76 |
| EfficientNetB0 + OCR boxes with text, attention, seed 7 | 78.8% | 79.1% | 0.39 | 0.18 | 0.13 | 0.03 | 0.34 | 0.32 | 0.79 | 0.76 |
| EfficientNetB0 synthetic-pretrained, image only | 73.1% | 78.0% | 0.41 | 0.19 | 0.06 | 0.06 | 0.41 | 0.56 | 0.73 | 0.79 |
| EfficientNetB0 synthetic-pretrained + OCR box set + axis head | 74.2% | 77.2% | 0.48 | 0.20 | 0.04 | 0.04 | 0.28 | 0.37 | 0.67 | 0.75 |
| EfficientNetB0 synthetic-pretrained + OCR boxes with text, attention + axis head | 72.0% | 80.5% | 0.37 | 0.13 | 0.03 | 0.08 | 0.38 | 0.41 | 0.75 | 0.77 |
| SigLIP fine-tuned, image only | 92.9% | 83.8% | 0.43 | 0.38 | 0.13 | 0.08 | 0.59 | 0.53 | 0.93 | 0.90 |
| SigLIP fine-tuned + 12 OCR rule features | 93.4% | 86.0% | 0.53 | 0.46 | 0.08 | 0.10 | 0.52 | 0.59 | 0.89 | 0.86 |
| SigLIP fine-tuned + OCR box set | 91.5% | 82.7% | 0.42 | 0.42 | 0.07 | 0.11 | 0.58 | 0.35 | 0.90 | 0.88 |
| SigLIP fine-tuned + OCR boxes with text, attention | 92.9% | 84.3% | 0.45 | 0.40 | 0.06 | 0.28 | 0.62 | 0.53 | 0.86 | 0.86 |

| change | caught | Hit@2 |
|---|---|---|
| EfficientNetB0 image only, seed 42 vs EfficientNetB0 image only, seed 7 | -2.1 [-12.9, +13.0] ➖ | -1.5 [-5.7, +2.2] ➖ |
| EfficientNetB0 + 12 OCR rule features, seed 42 vs EfficientNetB0 image only, seed 42 | +3.3 [-3.8, +12.4] ➖ | +1.1 [-2.0, +4.1] ➖ |
| EfficientNetB0 + 12 OCR rule features, seed 7 vs EfficientNetB0 image only, seed 7 | -3.3 [-16.3, +9.8] ➖ | -0.1 [-3.8, +3.9] ➖ |
| EfficientNetB0 + OCR box set, seed 42 vs EfficientNetB0 image only, seed 42 | +2.0 [-5.7, +11.9] ➖ | -1.2 [-5.0, +1.7] ➖ |
| EfficientNetB0 + OCR box set, seed 7 vs EfficientNetB0 image only, seed 7 | -0.9 [-11.9, +13.4] ➖ | +0.2 [-4.1, +4.2] ➖ |
| EfficientNetB0 + OCR boxes with text, attention, seed 42 vs EfficientNetB0 image only, seed 42 | +1.6 [-6.4, +9.3] ➖ | +1.0 [-2.6, +4.7] ➖ |
| EfficientNetB0 + OCR boxes with text, attention, seed 7 vs EfficientNetB0 image only, seed 7 | +2.4 [-4.5, +16.3] ➖ | +0.3 [-3.7, +3.9] ➖ |
| EfficientNetB0 synthetic-pretrained + OCR box set + axis head vs EfficientNetB0 synthetic-pretrained, image only | +0.5 [-8.2, +9.2] ➖ | -0.8 [-4.5, +3.2] ➖ |
| EfficientNetB0 synthetic-pretrained + OCR boxes with text, attention + axis head vs EfficientNetB0 synthetic-pretrained, image only | -1.3 [-7.5, +5.7] ➖ | +2.4 [-1.1, +5.7] ➖ |
| SigLIP fine-tuned + 12 OCR rule features vs SigLIP fine-tuned, image only | +0.6 [-2.5, +4.8] ➖ | +2.3 [-0.8, +5.7] ➖ |
| SigLIP fine-tuned + OCR box set vs SigLIP fine-tuned, image only | -0.6 [-4.6, +3.6] ➖ | -0.9 [-3.8, +2.0] ➖ |
| SigLIP fine-tuned + OCR boxes with text, attention vs SigLIP fine-tuned, image only | -0.7 [-5.7, +3.3] ➖ | +0.5 [-2.0, +3.5] ➖ |
