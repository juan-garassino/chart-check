# 9 issues instead of 12 (drop3)

Dropped: inappropriate item order, inverted axis, inappropriate axis range.

12-issue model scored on the kept issues → model trained on the kept issues, same test charts, paired 95% interval
of the difference (300 resamples). ✅ above 0, 🔻 below 0, ➖ within noise.

## Track 1

| model | caught at 10% false warnings | Hit@2 |
|---|---|---|
| E1 real only: effb0 | 57% → 57% ➖ | 77% → 77% ➖ |
| E1 real only: siglip_so400m + clip_l336 | 86% → 86% ➖ | 80% → 80% ➖ |
| E8 fine-tuned EfficientNetB0, ImageNet start | 57% → 65% ✅ | 72% → 76% ✅ |
| E8 fine-tuned EfficientNetB0, synthetic pretraining | 60% → 68% ➖ | 79% → 79% ➖ |
| E8 fine-tuned small CNN from scratch, real charts only | 36% → 20% 🔻 | 48% → 65% ✅ |
| E8 fine-tuned small CNN from scratch, synthetic pretraining | 43% → 33% 🔻 | 41% → 65% ✅ |
| E15 stacked: E14b | E8 | 86% → 86% ➖ | 84% → 83% ➖ |
| E19 stacked with the LLM: E14b | E8 | E17 | E18 | 91% → 92% ➖ | 91% → 91% ➖ |

Misleading test charts with only dropped issues (left out of Hit@2): 52.

## Track 2

| model | caught at 10% false warnings | Hit@2 |
|---|---|---|
| E1 real only: effb0 | 70% → 70% ➖ | 81% → 81% ➖ |
| E1 real only: siglip_so400m + clip_l336 | 88% → 88% ➖ | 86% → 86% ➖ |
| E8 fine-tuned EfficientNetB0, ImageNet start | 77% → 78% ➖ | 80% → 81% ➖ |
| E8 fine-tuned EfficientNetB0, synthetic pretraining | 74% → 75% ➖ | 82% → 81% ➖ |
| E8 fine-tuned small CNN from scratch, real charts only | 58% → 48% ➖ | 65% → 67% ➖ |
| E8 fine-tuned small CNN from scratch, synthetic pretraining | 54% → 35% ➖ | 60% → 76% ✅ |
| E15 stacked: E14b | E8 | 88% → 89% ➖ | 90% → 90% ➖ |
| E19 stacked with the LLM: E14b | E8 | E17 | E18 | 92% → 91% ➖ | 93% → 93% ➖ |

Misleading test charts with only dropped issues (left out of Hit@2): 14.
