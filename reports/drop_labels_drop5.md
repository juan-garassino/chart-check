# 7 issues instead of 12 (drop5)

Dropped: misrepresentation, inappropriate use of pie chart, discretized continuous variable, inappropriate use of line chart, inappropriate axis range.

12-issue model scored on the kept issues → model trained on the kept issues, same test charts, paired 95% interval
of the difference (300 resamples). ✅ above 0, 🔻 below 0, ➖ within noise.

## Track 1

| model | caught at 10% false warnings | Hit@2 |
|---|---|---|
| E1 real only: effb0 | 57% → 57% ➖ | 71% → 71% ➖ |
| E8 fine-tuned EfficientNetB0, ImageNet start | 57% → 63% ✅ | 63% → 71% ✅ |
| E8 fine-tuned EfficientNetB0, synthetic pretraining | 60% → 59% ➖ | 64% → 65% ➖ |
| E8 fine-tuned small CNN from scratch, real charts only | 36% → 21% 🔻 | 52% → 18% 🔻 |
| E8 fine-tuned small CNN from scratch, synthetic pretraining | 43% → 28% 🔻 | 58% → 64% ✅ |
| E15 stacked: E14b | E8 → E6 | E14b | E8 | 86% → 84% ➖ | 80% → 80% ➖ |
| E19 stacked with the LLM: E14b | E8 | E17 | E18 → E6 | E14b | E8 | E17 | E18 | 91% → 90% ➖ | 88% → 89% ➖ |

Misleading test charts with only dropped issues (left out of Hit@2): 741.

## Track 2

| model | caught at 10% false warnings | Hit@2 |
|---|---|---|
| E1 real only: effb0 | 70% → 70% ➖ | 72% → 72% ➖ |
| E1 real only: siglip_so400m + clip_l336 | 88% → 88% ➖ | 83% → 83% ➖ |
| E8 fine-tuned EfficientNetB0, ImageNet start | 77% → 76% ➖ | 74% → 76% ➖ |
| E8 fine-tuned EfficientNetB0, synthetic pretraining | 74% → 76% ➖ | 75% → 72% ➖ |
| E8 fine-tuned small CNN from scratch, real charts only | 58% → 45% ➖ | 75% → 63% 🔻 |
| E8 fine-tuned small CNN from scratch, synthetic pretraining | 54% → 46% ➖ | 63% → 67% ➖ |
| E15 stacked: E14b | E8 | 88% → 89% ➖ | 85% → 84% ➖ |
| E19 stacked with the LLM: E14b | E8 | E17 | E18 | 92% → 93% ➖ | 89% → 89% ➖ |

Misleading test charts with only dropped issues (left out of Hit@2): 190.
