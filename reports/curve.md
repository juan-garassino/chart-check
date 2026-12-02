# Does adding real charts buy performance?

The same 510 test charts for every point. 526 = the paper's training charts (the moved charts are just
dropped); then + 500, + 1,000 and + all 1,553 real charts moved out of the paper's test (2,077). Cells: caught at
10% false warnings · Hit@2, mean of seeds 42 and 7 (fewer marked). Changes: paired 95% interval per seed,
✅ / 🔻 only when both seeds agree.

| model | recipe | 526 real | 1,026 real | 1,526 real | 2,077 real |
|---|---|---|---|---|---|
| CNN from scratch | real only | 35.3% · 48.2% | 50.0% · 59.1% | 51.4% · 63.9% | 49.0% · 52.8% |
| CNN from scratch | synthetic → real | 38.6% · 48.5% | 61.2% · 61.7% | 59.3% · 64.2% | 45.4% · 59.8% |
| EfficientNetB0 | real only | 64.6% · 71.1% | 71.6% · 78.4% | 73.0% · 80.1% | 74.7% · 77.9% |
| EfficientNetB0 | synthetic → real | 59.4% · 71.8% | 67.3% · 75.7% | 73.3% · 77.0% | 77.5% · 78.1% |
| SigLIP | real only | 88.3% · 81.9% | 89.0% · 84.8% | 90.4% · 84.8% | 91.9% · 83.6% |
| SigLIP | synthetic → real | 83.3% · 84.0% | 88.5% · 87.4% | 89.6% · 89.2% | 92.7% · 88.8% |

Adding real charts (each point vs 526, same model and recipe, in points):

| model | recipe | 1,026: caught · Hit@2 | 1,526: caught · Hit@2 | 2,077: caught · Hit@2 |
|---|---|---|---|---|
| CNN from scratch | real only | +14.6 ➖ · +11.1 ✅ | +16.1 ➖ · +15.6 ✅ | +15.0 ➖ · +4.5 ➖ |
| CNN from scratch | synthetic → real | +24.0 ✅ · +13.1 ➖ | +23.3 ✅ · +15.4 ➖ | +7.6 ➖ · +11.2 ➖ |
| EfficientNetB0 | real only | +6.8 ➖ · +7.5 ✅ | +8.2 ➖ · +9.1 ✅ | +10.3 ➖ · +7.0 ✅ |
| EfficientNetB0 | synthetic → real | +8.4 ✅ · +4.1 ✅ | +13.1 ➖ · +5.3 ✅ | +16.5 ✅ · +6.5 ✅ |
| SigLIP | real only | +1.2 ➖ · +3.0 ➖ | +3.0 ➖ · +3.0 ➖ | +4.1 ➖ · +1.7 ➖ |
| SigLIP | synthetic → real | +4.9 ➖ · +3.4 ➖ | +6.5 ➖ · +5.3 ✅ | +9.4 ✅ · +4.8 ✅ |

Synthetic pretraining (synthetic → real vs real only, the same real charts, in points):

| model | 526: caught · Hit@2 | 1,026: caught · Hit@2 | 1,526: caught · Hit@2 | 2,077: caught · Hit@2 |
|---|---|---|---|---|
| CNN from scratch | +3.9 ➖ · +0.4 ➖ | +13.3 ➖ · +2.4 ➖ | +11.2 ➖ · +0.2 ➖ | -3.6 ➖ · +7.1 ➖ |
| EfficientNetB0 | -5.6 ➖ · +0.7 ➖ | -3.9 ➖ · -2.7 ➖ | -0.6 ➖ · -3.1 ➖ | +0.7 ➖ · +0.2 ➖ |
| SigLIP | -4.5 ➖ · +2.1 ➖ | -0.8 ➖ · +2.5 ➖ | -1.0 ➖ · +4.4 ✅ | +0.8 ➖ · +5.2 ✅ |

Website only (no image), the shortcut bar on the same charts: trained on 526: 76.4% · 68.8%, trained on 2,077: 76.4% · 69.7%
