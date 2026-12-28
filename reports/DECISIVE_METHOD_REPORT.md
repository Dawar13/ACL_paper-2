# Decisive run (LoRA lr 0.0002, step 150): DONE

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

## Method (RU, HI): no verdict

GO iff ours - baseline >= 8.0 (RU/HI average) with 95% lower bound > 0 and positive in both languages; ours - no reader >= 15.0; with ours on, supplied-fact drop <= 2.0 vs no reader and perplexity ratio <= 1.1 vs the parent, in RU and in HI

Locked on V before P: ours = R3_paired, baseline = R1_single; V paired (RU/HI average): R1_single 17.1, R2_align 5.9, R3_paired 19.2, R5_paired_effect 19.0

| arm | RU paired | HI paired | RU supplied acc / drop vs none | HI supplied acc / drop vs none | perplexity ratio RU / HI | Belebele QA drop RU / HI (95% CI) |
|---|---|---|---|---|---|---|
| R0_none | 13.6 | 5.0 | 92.2 / 0.0 | 91.4 / 0.0 | 1.031 / 1.043 | -5.0 [-10.0, -0.5] / -10.0 [-17.5, -3.0] |
| R1_single | 24.0 | 6.1 | 97.2 / -5.0 | 77.0 / 14.4 | 1.065 / 1.170 | -0.5 [-6.0, 5.0] / 4.0 [-2.0, 9.5] |
| R2_align | 10.1 | 3.2 | 90.9 / 1.4 | 90.9 / 0.5 | 1.219 / 1.459 | 13.0 [6.5, 19.5] / 3.5 [-3.5, 10.5] |
| R3_paired | 23.0 | 6.2 | 98.6 / -6.4 | 74.1 / 17.2 | 1.056 / 1.107 | -4.5 [-10.5, 1.0] / 5.5 [-1.0, 12.0] |
| R5_paired_effect | 22.8 | 5.2 | 98.5 / -6.2 | 71.1 / 20.2 | 1.053 / 1.121 | -4.0 [-10.0, 1.5] / 8.0 [0.5, 15.5] |

| contrast (points, entity-clustered 95% CI) | RU/HI average | RU | HI |
|---|---|---|---|
| ours - baseline | -0.4 [-2.1, 1.2] | -1.0 [-3.8, 1.9] | 0.1 [-1.6, 2.1] |
| ours - no reader | 5.3 [3.4, 7.2] | 9.4 [5.9, 13.0] | 1.2 [-0.5, 3.1] |
| R3 - R1 (pairing ablation) | -0.4 [-2.1, 1.2] | | |
| R5 - R3 (effect term) | -0.6 [-1.6, 0.4] | | |
| R2 - no reader | -2.6 [-4.2, -1.1] | | |

Checks: {"ours_vs_base": false, "ours_vs_base_positive_each_lang": false, "ours_vs_none": false, "supplied_drop": false, "perplexity": false}

Debug overfit (RU): PASS, paired train 100.0

Minutes in this run: 37.8
