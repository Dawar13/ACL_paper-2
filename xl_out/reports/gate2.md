| method | lang | condition | n | mean acc | PCA (changed) | stability (unchanged) |
|---|---|---|---|---|---|---|
| combined | de | memory | 2000 | 8.8 [7.9, 9.7] | 0.3 [0.0, 0.7] | 3.5 [2.3, 4.7] |
| combined | hi | memory | 2000 | 8.4 [7.5, 9.4] | 0.2 [0.0, 0.5] | 6.3 [4.8, 7.9] |
| combined | ru | memory | 2000 | 8.6 [7.6, 9.6] | 0.7 [0.2, 1.2] | 3.8 [2.6, 4.9] |
| paired_effect | de | memory | 2000 | 9.4 [8.5, 10.3] | 0.9 [0.4, 1.5] | 1.9 [1.1, 2.8] |
| paired_effect | hi | memory | 2000 | 8.3 [7.4, 9.2] | 0.6 [0.2, 1.1] | 3.6 [2.4, 4.8] |
| paired_effect | ru | memory | 2000 | 9.1 [8.2, 10.1] | 0.6 [0.2, 1.1] | 3.8 [2.7, 4.9] |
| paired_effect_ceiling | de | ceiling | 2000 | 99.4 [99.1, 99.7] | 98.4 [97.6, 99.1] | 99.6 [99.2, 99.9] |
| paired_effect_ceiling | hi | ceiling | 2000 | 98.1 [97.5, 98.6] | 97.5 [96.6, 98.5] | 97.5 [96.4, 98.4] |
| paired_effect_ceiling | ru | ceiling | 2000 | 88.8 [87.5, 90.0] | 80.0 [77.6, 82.4] | 88.2 [86.0, 90.3] |
| vanilla | de | ceiling | 2000 | 99.7 [99.5, 99.9] | 99.2 [98.6, 99.7] | 99.8 [99.5, 100.0] |
| vanilla | de | memory | 2000 | 14.9 [13.6, 16.1] | 1.6 [0.9, 2.3] | 8.8 [7.1, 10.7] |
| vanilla | de | replay | 600 | 17.3 [15.1, 19.6] | 1.3 [0.3, 2.7] | 9.5 [6.3, 13.0] |
| vanilla | en | ceiling | 2000 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| vanilla | en | memory | 2000 | 66.5 [64.7, 68.2] | 47.5 [44.3, 50.9] | 48.7 [45.5, 52.1] |
| vanilla | hi | ceiling | 2000 | 97.0 [96.4, 97.6] | 95.1 [93.8, 96.4] | 96.5 [95.4, 97.6] |
| vanilla | hi | memory | 2000 | 9.3 [8.3, 10.2] | 0.8 [0.3, 1.4] | 3.5 [2.4, 4.6] |
| vanilla | hi | replay | 600 | 9.9 [8.1, 11.9] | 0.3 [0.0, 1.0] | 5.4 [2.9, 8.1] |
| vanilla | ru | ceiling | 2000 | 95.2 [94.5, 96.0] | 91.6 [90.1, 93.2] | 95.0 [93.7, 96.3] |
| vanilla | ru | memory | 2000 | 14.7 [13.4, 15.9] | 3.1 [2.2, 4.2] | 8.1 [6.5, 9.9] |
| vanilla | ru | replay | 600 | 14.4 [12.3, 16.6] | 2.3 [0.9, 4.0] | 8.5 [5.3, 11.8] |

| method | lang | acc / English acc | acc / in-context ceiling |
|---|---|---|---|
| combined | de | 13.2% | 8.8% |
| combined | hi | 12.7% | 8.7% |
| combined | ru | 12.9% | 9.0% |
| paired_effect | de | 14.1% | 9.4% |
| paired_effect | hi | 12.5% | 8.6% |
| paired_effect | ru | 13.7% | 9.6% |
| vanilla | de | 22.4% | 14.9% |
| vanilla | hi | 14.0% | 9.6% |
| vanilla | ru | 22.1% | 15.4% |

Gate 2: paired_effect minus combined (PCA, same facts, entity-clustered 95% CI)

- de: +0.6 points [-0.1, +1.3]
- hi: +0.4 points [-0.1, +1.0]
- ru: -0.1 points [-0.8, +0.6]
