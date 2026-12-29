# Decisive run (LoRA lr 0.0002, step 150): HARD_STOP

Reason: non-finite reader loss: R1_single ru, steps [2, 3, 4, 5, 6]

## Written states (recorded; health judged at the end)

| state | EN held-out | supplied EN / DE / RU / HI | perplexity ratio EN / DE / RU / HI |
|---|---|---|---|
| P1A | 91.8 | 99.0 / 96.5 / 98.5 / 97.5 | 1.029 / 1.041 / 1.031 / 1.043 |
| P1B | 89.9 | 100.0 / 100.0 / 98.0 / 97.0 | 1.022 / 1.035 / 1.023 / 1.031 |
| P2A | 87.1 | 87.0 / 93.0 / 80.0 / 80.0 | 1.028 / 1.044 / 1.026 / 1.041 |
| P2B | 89.5 | 100.0 / 98.5 / 92.5 / 90.5 | 1.021 / 1.041 / 1.024 / 1.035 |
| VA | 94.1 | 98.5 / 92.5 / 94.0 / 95.0 | 1.019 / 1.035 / 1.027 / 1.038 |
| VB | 93.0 | 99.5 / 98.5 / 92.5 / 97.5 | 1.024 / 1.035 / 1.025 / 1.040 |
| C1A | 92.6 | 100.0 / 99.0 / 98.5 / 96.0 | 1.030 / 1.042 / 1.028 / 1.043 |
| C1B | 93.8 | 95.5 / 92.5 / 93.0 / 90.0 | 1.034 / 1.041 / 1.027 / 1.030 |
| C2A | 92.0 | 97.0 / 93.5 / 86.5 / 86.5 | 1.018 / 1.031 / 1.026 / 1.041 |
| C2B | 89.4 | 88.5 / 86.5 / 82.0 / 71.0 | 1.027 / 1.043 / 1.025 / 1.041 |
| C3A | 83.5 | 99.5 / 99.5 / 92.5 / 94.0 | 1.030 / 1.048 / 1.034 / 1.047 |
| C3B | 92.6 | 98.5 / 95.5 / 96.0 / 95.0 | 1.021 / 1.033 / 1.029 / 1.040 |
| C4A | 89.4 | 99.5 / 98.5 / 95.0 / 95.5 | 1.040 / 1.044 / 1.036 / 1.050 |
| C4B | 87.4 | 95.0 / 92.5 / 83.0 / 85.0 | 1.024 / 1.036 / 1.025 / 1.036 |

## Premise (P1+P2, no reader): no verdict

GO iff, for RU and HI, (closed-book paired gap EN-target) - (supplied-fact paired gap EN-target) >= 20.0 with entity-clustered 95% lower bound > 0, AND supplied-fact accuracy >= 90.0 in world A and world B for EN, RU, HI (P1+P2, no reader)

| language | closed-book paired | supplied-fact paired | supplied acc world A / B | closed gap EN-l | supplied gap EN-l | excess gap (closed - supplied) |
|---|---|---|---|---|---|---|
| EN | 83.8 | 95.8 | 95.4 / 99.9 | - | - | - |
| DE | 23.8 | 94.9 | 95.7 / 98.6 | 60.0 [55.8, 64.1] | 0.9 [-1.5, 3.1] | 59.1 [54.5, 63.7] |
| RU | 13.6 | 85.9 | 91.3 / 95.1 | 70.1 [66.5, 74.0] | 9.9 [6.5, 13.4] | 60.2 [55.8, 65.0] |
| HI | 5.0 | 84.1 | 87.9 / 93.9 | 78.8 [75.2, 82.1] | 11.6 [8.6, 14.5] | 67.1 [62.9, 71.2] |

Checks: {"excess_gap": {"ru": true, "hi": true}, "supplied_floor": {"en/acc_A": true, "en/acc_B": true, "ru/acc_A": true, "ru/acc_B": true, "hi/acc_A": false, "hi/acc_B": true}}

Debug overfit (RU): PASS, paired train 100.0

Minutes in this run: 22.9
