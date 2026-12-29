# Phase 1 decision (draft computed by wo.eval.decide; check every number before signing off)

Results: `results/gate1,results/gate2`. Thresholds: `configs/phase1.yaml`. Bootstrap: entity-clustered, 2000 resamples.

## Gate 1: is the problem real?

- **G1a** English acc 66.5 [64.7, 68.2] (need >= 80.0), English PCA 47.5 [44.3, 50.9] (need >= 70.0) -> **FAIL**

| lang | memory acc | ceiling acc | memory / ceiling | memory PCA | replay acc (same facts) | memory acc (same facts) | replay gain (points) |
|---|---|---|---|---|---|---|---|
| de | 14.9 [13.6, 16.1] | 99.7 [99.5, 99.9] | 14.9% | 1.6 [0.9, 2.3] | 17.3 | 16.6 | +0.8 [-1.0, +2.7] |
| ru | 14.7 [13.4, 15.9] | 95.2 [94.5, 96.0] | 15.4% | 3.1 [2.2, 4.2] | 14.4 | 14.4 | +0.0 [-1.3, +1.3] |
| hi | 9.3 [8.3, 10.2] | 97.0 [96.4, 97.6] | 9.6% | 0.8 [0.3, 1.4] | 9.9 | 8.8 | +1.2 [+0.2, +2.2] |

- **G1b** ceiling >= 70.0% in 3/3 languages (need 2) -> **PASS**
- **G1c** memory <= 60.0% of ceiling in 3/3 languages (need 2) -> **PASS**
- **G1d** (signal) replay gain >= 10 points in 0 languages (need 1) -> **LOW (plan: points to the value side; caveat: replay forces English routing only at the last prompt position, so it cannot rule out addressing at entity tokens)**

## Gate 2: does the method work, and is it new?

| method | de PCA | ru PCA | hi PCA | de stability | ru stability | hi stability |
|---|---|---|---|---|---|---|
| vanilla | 1.6 [0.9, 2.3] | 3.1 [2.2, 4.2] | 0.8 [0.3, 1.4] | 8.8 [7.1, 10.7] | 8.1 [6.5, 9.9] | 3.5 [2.4, 4.6] |
| combined | 0.3 [0.0, 0.7] | 0.7 [0.2, 1.2] | 0.2 [0.0, 0.5] | 3.5 [2.3, 4.7] | 3.8 [2.6, 4.9] | 6.3 [4.8, 7.9] |
| paired_effect | 0.9 [0.4, 1.5] | 0.6 [0.2, 1.1] | 0.6 [0.2, 1.1] | 1.9 [1.1, 2.8] | 3.8 [2.7, 4.9] | 3.6 [2.4, 4.8] |

| lang | paired_effect PCA - vanilla PCA (points) | paired_effect - combined PCA (points, 95% CI) | ceiling with adapters | ceiling without | drop (points) |
|---|---|---|---|---|---|
| de | -0.7 | +0.6 [-0.1, +1.3] | 99.4 | 99.7 | +0.3 |
| ru | -2.6 | -0.1 [-0.8, +0.6] | 88.8 | 95.2 | +6.5 |
| hi | -0.2 | +0.4 [-0.1, +1.0] | 98.1 | 97.0 | -1.1 |

- **G2a** paired_effect >= vanilla + 20 PCA points in 0/3 (need 2) -> **FAIL**
- **G2b** paired_effect - combined >= +8 points with CI > 0 in 0/3 (need 2) -> **FAIL**
- **G2c** |ceiling with adapters - ceiling without| <= 2 points in 2/3 languages measured (all 3 required) -> **FAIL**
- **G2d** eval-world checksums constant across all logged checks: True; eval runs read the checksummed files: True; adapters with missing/eval-overlapping training entities: none -> **PASS**

## Decision: **RED (G1a: fix writing first)**

Before -> after, in plain words: fill in after reading the tables (draft only).
