# Averaging trained networks (test charts, caught at 10% false warnings · Hit@2)

## t1 (2,073 test charts)

| networks | caught | Hit@2 |
|---|---|---|
| SigLIP real only, seed 42 | 89.7% | 81.0% |
| SigLIP real only, seed 7 | 87.6% | 82.2% |
| SigLIP real only, 2 seeds averaged | 89.7% | 84.4% |
| SigLIP synthetic → real, 2 seeds averaged | 89.4% | 86.9% |
| SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2) | 91.5% | 88.3% |
| SigLIP ×2 + EfficientNetB0 ×2 averaged | 88.5% | 83.8% |

- SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2) − seed 42: caught +1.9 [+0.3, +3.8] · Hit@2 +7.2 [+5.5, +9.1]
- SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2) − seed 7: caught +3.4 [+1.6, +5.6] · Hit@2 +6.2 [+4.6, +7.9]

## t2 (522 test charts)

| networks | caught | Hit@2 |
|---|---|---|
| SigLIP real only, seed 42 | 92.9% | 83.8% |
| SigLIP real only, seed 7 | 90.1% | 83.5% |
| SigLIP real only, 2 seeds averaged | 92.3% | 88.2% |
| SigLIP synthetic → real, 2 seeds averaged | 94.2% | 91.8% |
| SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2) | 94.0% | 91.2% |
| SigLIP ×2 + EfficientNetB0 ×2 averaged | 89.8% | 86.8% |

- SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2) − seed 42: caught +1.4 [-1.5, +5.5] · Hit@2 +7.3 [+4.2, +10.2]
- SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2) − seed 7: caught +3.7 [+0.3, +7.4] · Hit@2 +7.6 [+4.7, +11.0]
