# Phase 1 final: Read-Point Writing (RPW) go/no-go, Qwen2.5-1.5B-Instruct

Run status **DONE**; 136.97 controller minutes; started 2026-12-29 14:06:58 UTC, finished 2026-12-29 16:23:56 UTC. Billed: 153 minutes on VM rpw-phase1 (created 13:56:32 UTC as 640035; paused 16:24:42 UTC after a guard packing bug; resumed as 640358; deleted 16:29:31 UTC, no longer listed 16:30:07 UTC; billed time counted creation to deletion including the pause). 4 files copied, every sha256 verified; adapter weights not copied.
Numbers: P1+P2 (200 invented companies, 400 changed facts per world pair), held-out phrasings, closed-book paired accuracy (both worlds right), changed facts, entity-clustered 95% CI (2,000 draws, seed 270129). Decisions and fixed gates: reports/DECISIONS_LOG.md, 29 Dec 13:10 UTC (written before any GPU work).

## Verdict: **NO-GO**

GO in setting(s): none; STRONG GO in: none.

| gate | rule | S1 | S2 |
|---|---|---|---|
| G0 | P0-method at block 24 recovers ≥ 85% in DE, RU, FR, ZH | PASS: DE 99.0, RU 99.2, FR 97.2, ZH 100.0 | (same) |
| G1 | RPW DE and RU: recovery ≥ 40% and (RPW − W0) lower CI ≥ +10 | fail: DE rec -28.3%, lo -22.2; RU rec -26.8%, lo -19.2 | fail: DE rec -28.3%, lo -22.1; RU rec -25.8%, lo -18.9 |
| G2 | FR and ZH recovery ≥ 40% | fail: FR -53.1%; ZH -68.1% | fail: FR -53.8%; ZH -68.8% |
| G3 | RPW − max(OCD, DCD, LEG), mean {FR, ZH, ES, HI} ≥ +8, lower CI > 0 | fail: vs DCD-S1 -23.0 [-25.4, -20.7] | fail: vs OCD-S2 -44.0 [-46.9, -41.1] |
| G4 | EN held-out ≥ 85; supplied ≥ W0 − 2; fidelity ≥ 90 (DE RU FR ZH); ppl ≤ ×1.10 | fail: EN held-out 9.1 | fail: EN held-out 9.9 |

## Main table: closed-book paired accuracy (ceiling recovery %)

| arm | EN | DE | RU | HI | FR | ZH | ES |
|---|---|---|---|---|---|---|---|
| teacher ceiling (§0) | 99.9 | 85.5 | 74.5 | 25.6 | 84.6 | 96.6 | 76.1 |
| W0 | 83.9 [80.8, 86.9] | 19.0 [15.8, 22.4] | 15.9 [12.4, 19.5] | 5.5 [3.6, 7.5] | 29.6 [25.5, 34.0] | 39.5 [35.0, 44.1] | 17.6 [14.8, 20.8] |
| RPW-S1 | 0.0 [0.0, 0.0] (-524.4%) | 0.2 [0.0, 0.6] (-28.3%) | 0.2 [0.0, 0.8] (-26.8%) | 0.1 [0.0, 0.4] (-26.9%) | 0.4 [0.0, 0.9] (-53.1%) | 0.6 [0.0, 1.4] (-68.1%) | 0.2 [0.0, 0.8] (-29.7%) |
| RPW-S2 | 0.2 [0.0, 0.6] (-523.1%) | 0.2 [0.0, 0.6] (-28.3%) | 0.8 [0.0, 1.8] (-25.8%) | 0.0 [0.0, 0.0] (-27.4%) | 0.0 [0.0, 0.0] (-53.8%) | 0.2 [0.0, 0.8] (-68.8%) | 0.0 [0.0, 0.0] (-30.1%) |
| OCD-S1 | 82.9 [79.6, 86.2] (-6.2%) | 18.8 [15.2, 22.5] (-0.3%) | 18.1 [14.8, 21.6] (3.8%) | 3.1 [1.8, 4.8] (-11.9%) | 28.6 [24.8, 32.9] (-1.8%) | 39.0 [34.6, 43.9] (-0.9%) | 17.8 [14.6, 20.9] (0.3%) |
| DCD-S1 | 85.1 [82.5, 87.6] (7.5%) | 18.9 [15.4, 22.4] (-0.2%) | 16.0 [12.8, 19.4] (0.2%) | 4.1 [2.5, 5.9] (-7.0%) | 28.5 [24.4, 32.8] (-2.0%) | 41.0 [36.4, 45.3] (2.6%) | 19.8 [16.5, 23.4] (3.8%) |
| LEG-S1 | 79.5 [75.9, 83.0] (-27.5%) | 15.0 [11.9, 18.5] (-6.0%) | 14.1 [11.2, 17.2] (-3.1%) | 3.0 [1.6, 4.5] (-12.4%) | 25.4 [21.5, 29.1] (-7.6%) | 35.6 [31.1, 40.0] (-6.8%) | 13.6 [10.6, 16.8] (-6.8%) |
| OCD-S2 | 95.6 [94.0, 97.1] (73.1%) | 60.1 [55.9, 64.1] (61.8%) | 54.9 [50.4, 59.1] (66.6%) | 13.4 [10.4, 16.2] (39.3%) | 59.5 [54.9, 63.9] (54.4%) | 61.6 [56.9, 66.1] (38.7%) | 41.8 [37.4, 46.4] (41.4%) |
| DCD-S2 | 94.4 [92.4, 96.2] (65.6%) | 58.4 [54.1, 62.6] (59.2%) | 51.2 [47.0, 55.8] (60.2%) | 12.6 [9.9, 15.5] (35.3%) | 54.9 [50.4, 59.4] (46.0%) | 63.6 [59.2, 68.1] (42.2%) | 41.1 [36.6, 45.8] (40.2%) |
| A1_word-S1 | 80.2 [77.0, 83.5] (-23.1%) | 15.8 [12.6, 19.0] (-4.8%) | 12.4 [9.4, 15.4] (-6.0%) | 2.1 [1.0, 3.4] (-16.9%) | 25.4 [21.5, 29.5] (-7.6%) | 38.1 [33.1, 42.8] (-2.5%) | 14.1 [11.1, 17.2] (-6.0%) |
| A2_allblocks-S1 | 0.1 [0.0, 0.4] (-523.8%) | 0.5 [0.1, 1.0] (-27.8%) | 0.1 [0.0, 0.4] (-27.0%) | 0.1 [0.0, 0.4] (-26.9%) | 0.2 [0.0, 0.6] (-53.5%) | 0.1 [0.0, 0.4] (-69.0%) | 0.4 [0.0, 1.0] (-29.4%) |
| A3_onepos-S1 | 1.0 [0.2, 1.9] (-518.1%) | 0.1 [0.0, 0.4] (-28.4%) | 0.8 [0.1, 1.5] (-25.8%) | 0.4 [0.0, 0.9] (-25.4%) | 0.4 [0.0, 0.9] (-53.1%) | 1.6 [0.6, 2.8] (-66.4%) | 0.2 [0.0, 0.6] (-29.7%) |
| A4_t20-S1 | 0.1 [0.0, 0.4] (-523.8%) | 0.1 [0.0, 0.4] (-28.4%) | 0.1 [0.0, 0.4] (-27.0%) | 0.2 [0.0, 0.6] (-26.4%) | 0.6 [0.0, 1.4] (-52.7%) | 0.2 [0.0, 0.8] (-68.8%) | 0.4 [0.0, 0.8] (-29.4%) |

RPW − W0 (points, 95% CI):

| arm | EN | DE | RU | HI | FR | ZH | ES |
|---|---|---|---|---|---|---|---|
| RPW-S1 − W0 | -83.9 [-86.9, -80.8] | -18.8 [-22.2, -15.4] | -15.6 [-19.2, -12.2] | -5.4 [-7.4, -3.5] | -29.2 [-33.5, -25.2] | -38.9 [-43.5, -34.2] | -17.4 [-20.4, -14.6] |
| RPW-S2 − W0 | -83.6 [-86.6, -80.5] | -18.8 [-22.1, -15.5] | -15.1 [-18.9, -11.5] | -5.5 [-7.5, -3.6] | -29.6 [-34.0, -25.5] | -39.2 [-43.8, -34.8] | -17.6 [-20.8, -14.8] |
| OCD-S1 − W0 | -1.0 [-4.1, 2.4] | -0.2 [-3.8, 3.5] | 2.2 [-1.5, 6.1] | -2.4 [-4.5, -0.1] | -1.0 [-5.0, 2.9] | -0.5 [-4.8, 4.0] | 0.1 [-3.4, 3.8] |
| DCD-S1 − W0 | 1.2 [-2.0, 4.4] | -0.1 [-4.2, 3.9] | 0.1 [-3.6, 3.8] | -1.4 [-3.2, 0.5] | -1.1 [-5.5, 3.1] | 1.5 [-3.4, 6.1] | 2.1 [-1.2, 5.5] |
| LEG-S1 − W0 | -4.4 [-8.2, -0.6] | -4.0 [-7.4, -0.4] | -1.8 [-5.1, 1.6] | -2.5 [-4.4, -0.5] | -4.2 [-8.8, 0.1] | -3.9 [-8.6, 1.0] | -4.0 [-7.3, -1.0] |
| OCD-S2 − W0 | 11.8 [8.5, 14.9] | 41.1 [36.1, 45.8] | 39.0 [33.9, 43.8] | 7.9 [5.5, 10.5] | 29.9 [25.0, 34.4] | 22.1 [16.7, 27.4] | 24.1 [20.0, 28.1] |
| DCD-S2 − W0 | 10.5 [7.2, 13.8] | 39.4 [34.6, 44.1] | 35.4 [31.0, 39.9] | 7.1 [4.6, 9.6] | 25.2 [20.4, 30.0] | 24.1 [19.5, 28.7] | 23.5 [19.1, 27.9] |
| A1_word-S1 − W0 | -3.6 [-7.2, 0.0] | -3.2 [-7.1, 0.4] | -3.5 [-7.0, 0.1] | -3.4 [-5.6, -1.2] | -4.2 [-8.5, -0.1] | -1.4 [-6.4, 3.4] | -3.5 [-7.1, 0.2] |
| A2_allblocks-S1 − W0 | -83.8 [-86.9, -80.6] | -18.5 [-21.9, -15.4] | -15.8 [-19.4, -12.2] | -5.4 [-7.4, -3.5] | -29.4 [-33.6, -25.4] | -39.4 [-43.9, -34.9] | -17.2 [-20.2, -14.5] |
| A3_onepos-S1 − W0 | -82.9 [-86.0, -79.8] | -18.9 [-22.2, -15.6] | -15.1 [-18.6, -11.8] | -5.1 [-7.2, -3.1] | -29.2 [-33.6, -25.2] | -37.9 [-42.6, -33.4] | -17.4 [-20.5, -14.5] |
| A4_t20-S1 − W0 | -83.8 [-86.8, -80.5] | -18.9 [-22.4, -15.6] | -15.8 [-19.5, -12.2] | -5.2 [-7.2, -3.4] | -29.0 [-33.4, -24.9] | -39.2 [-43.9, -34.7] | -17.2 [-20.3, -14.4] |

## Supplied-fact paired accuracy (Phase 1 condition), English held-out, perplexity

Perplexity ratio vs the parent: per language, the largest of the 4 states (mean of the 4 in brackets).

| arm | sup EN | sup DE | sup RU | sup HI | EN held-out | ppl EN | ppl DE | ppl RU | ppl HI |
|---|---|---|---|---|---|---|---|---|---|
| W0 | 99.4 [98.6, 99.9] | 93.2 [91.2, 95.1] | 83.1 [79.8, 86.5] | 80.6 [76.9, 83.9] | 89.6 | ×1.034 (1.027) | ×1.043 (1.039) | ×1.031 (1.027) | ×1.040 (1.037) |
| RPW-S1 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 97.1 [95.5, 98.5] | 98.6 [97.8, 99.4] | 9.1 | ×1.002 (1.000) | ×1.000 (0.999) | ×1.000 (1.000) | ×1.000 (0.999) |
| RPW-S2 | 100.0 [100.0, 100.0] | 99.8 [99.2, 100.0] | 98.8 [97.8, 99.6] | 99.6 [99.1, 100.0] | 9.9 | ×1.000 (0.999) | ×1.002 (1.000) | ×1.002 (1.000) | ×1.001 (0.998) |
| OCD-S1 | 99.9 [99.6, 100.0] | 99.8 [99.4, 100.0] | 98.5 [97.4, 99.4] | 97.9 [96.9, 98.9] | 89.2 | ×1.018 (1.015) | ×1.018 (1.015) | ×1.013 (1.011) | ×1.008 (1.007) |
| DCD-S1 | 99.9 [99.6, 100.0] | 100.0 [100.0, 100.0] | 99.2 [98.2, 100.0] | 96.9 [95.8, 98.0] | 91.0 | ×1.016 (1.014) | ×1.019 (1.016) | ×1.011 (1.009) | ×1.007 (1.006) |
| LEG-S1 | 99.9 [99.6, 100.0] | 99.9 [99.6, 100.0] | 94.2 [92.0, 96.2] | 95.0 [93.5, 96.5] | 87.7 | ×1.015 (1.013) | ×1.027 (1.021) | ×1.011 (1.010) | ×1.015 (1.014) |
| OCD-S2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 97.8 [96.2, 99.0] | 96.8 [95.2, 98.1] | 97.8 | ×1.014 (1.011) | ×1.022 (1.018) | ×1.009 (1.006) | ×1.004 (1.004) |
| DCD-S2 | 100.0 [100.0, 100.0] | 99.9 [99.6, 100.0] | 98.0 [96.6, 99.1] | 97.2 [96.1, 98.4] | 96.6 | ×1.013 (1.011) | ×1.019 (1.017) | ×1.008 (1.006) | ×1.005 (1.004) |
| A1_word-S1 | 99.9 [99.6, 100.0] | 99.4 [98.8, 99.9] | 99.5 [98.8, 100.0] | 96.9 [95.6, 98.0] | 86.4 | ×1.016 (1.015) | ×1.020 (1.018) | ×1.012 (1.011) | ×1.007 (1.006) |
| A2_allblocks-S1 | 100.0 [100.0, 100.0] | 99.9 [99.6, 100.0] | 95.0 [92.8, 97.0] | 99.8 [99.2, 100.0] | 9.2 | ×1.001 (1.000) | ×1.000 (0.999) | ×1.000 (0.999) | ×1.001 (1.000) |
| A3_onepos-S1 | 99.9 [99.6, 100.0] | 100.0 [100.0, 100.0] | 95.5 [93.5, 97.2] | 99.5 [99.0, 99.9] | 12.1 | ×0.999 (0.998) | ×1.000 (1.000) | ×1.000 (0.999) | ×1.000 (1.000) |
| A4_t20-S1 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 97.5 [96.0, 98.8] | 99.8 [99.2, 100.0] | 8.8 | ×0.999 (0.998) | ×0.999 (0.999) | ×1.000 (1.000) | ×1.003 (1.000) |

## Fidelity and question → English answer

Fidelity = on changed-fact items whose target label differs from the English label, the share whose argmax over the union candidate set (target + English labels) is a target label. Q → EN = target-language question, English answer.

| arm | fid DE | fid RU | fid HI | fid FR | fid ZH | fid ES | Q→EN DE | Q→EN RU | Q→EN HI | Q→EN FR | Q→EN ZH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W0 | 52.2 | 16.0 | 22.2 | 69.0 | 86.2 | 68.6 | 31.8 [27.9, 35.8] | 57.5 [53.1, 62.1] | 23.5 [19.6, 27.4] | 36.2 [32.4, 40.4] | 67.5 [63.0, 72.1] |
| RPW-S1 | 100.0 | 95.5 | 79.4 | 99.4 | 99.9 | 99.8 | 0.2 [0.0, 0.6] | 0.1 [0.0, 0.4] | 0.1 [0.0, 0.4] | 0.2 [0.0, 0.6] | 0.9 [0.1, 1.8] |
| RPW-S2 | 100.0 | 98.6 | 84.2 | 98.9 | 99.8 | 99.8 | 0.1 [0.0, 0.4] | 0.2 [0.0, 0.6] | 0.1 [0.0, 0.4] | 0.0 [0.0, 0.0] | 0.6 [0.1, 1.4] |
| OCD-S1 | 90.1 | 44.0 | 63.8 | 83.8 | 91.5 | 78.7 | 23.6 [19.6, 27.6] | 45.4 [40.5, 50.4] | 11.1 [8.6, 13.9] | 29.4 [25.4, 33.4] | 61.6 [57.0, 66.4] |
| DCD-S1 | 93.2 | 58.7 | 60.5 | 83.9 | 92.7 | 77.5 | 22.6 [19.0, 26.5] | 42.2 [37.8, 46.8] | 6.6 [4.8, 8.6] | 30.1 [26.0, 34.2] | 57.0 [52.2, 61.9] |
| LEG-S1 | 65.7 | 32.7 | 27.4 | 75.9 | 93.0 | 75.7 | 21.6 [18.0, 25.4] | 49.5 [44.9, 54.2] | 21.5 [18.2, 25.2] | 26.8 [23.0, 30.5] | 56.1 [51.0, 61.3] |
| OCD-S2 | 72.4 | 36.3 | 51.8 | 57.8 | 76.3 | 52.0 | 88.9 [85.9, 91.4] | 91.9 [89.4, 94.0] | 28.1 [23.8, 32.4] | 70.9 [66.6, 74.9] | 90.9 [88.0, 93.5] |
| DCD-S2 | 70.8 | 37.7 | 60.6 | 63.0 | 84.6 | 52.0 | 89.9 [87.1, 92.5] | 93.4 [90.9, 95.6] | 21.6 [18.2, 25.2] | 67.9 [63.7, 71.9] | 87.2 [84.1, 90.4] |
| A1_word-S1 | 96.1 | 63.2 | 70.5 | 85.3 | 98.0 | 82.9 | 17.6 [14.0, 21.2] | 36.6 [31.9, 41.1] | 4.2 [2.7, 6.0] | 21.8 [18.2, 25.5] | 51.7 [46.9, 56.5] |
| A2_allblocks-S1 | 100.0 | 98.1 | 79.0 | 99.5 | 99.8 | 100.0 | 0.1 [0.0, 0.4] | 0.4 [0.0, 0.9] | 0.2 [0.0, 0.6] | 0.1 [0.0, 0.4] | 0.9 [0.1, 1.8] |
| A3_onepos-S1 | 100.0 | 99.6 | 90.8 | 100.0 | 99.6 | 99.6 | 0.9 [0.2, 1.6] | 0.9 [0.1, 1.8] | 0.4 [0.0, 0.9] | 0.2 [0.0, 0.6] | 2.0 [0.8, 3.2] |
| A4_t20-S1 | 99.7 | 99.8 | 83.1 | 99.3 | 100.0 | 92.3 | 0.5 [0.1, 1.0] | 0.2 [0.0, 0.6] | 0.4 [0.0, 0.9] | 0.1 [0.0, 0.4] | 0.6 [0.1, 1.2] |

## P0 positive control (parent, no training; 400-fact subset, held-out template 0, both worlds)

Teacher states after block L written into the closed-book run at the method's aligned positions (method) or at every position after where the fact line sits (all). Item accuracy %, recovery = (patched − closed) / (teacher − closed).

| condition | EN | DE | RU | HI | FR | ZH |
|---|---|---|---|---|---|---|
| closed | 9.5 | 5.9 | 7.5 | 8.4 | 6.9 | 10.4 |
| teacher | 100.0 | 93.8 | 84.4 | 43.1 | 92.2 | 98.1 |
| method@22 | 99.0 (98.9%) | 61.9 (63.7%) | 71.2 (82.8%) | 35.4 (77.8%) | 59.8 (62.0%) | 93.1 (94.3%) |
| all@22 | 99.2 (99.1%) | 62.3 (64.2%) | 70.9 (82.4%) | 36.4 (80.7%) | 60.0 (62.3%) | 94.4 (95.8%) |
| method@24 | 100.0 (100.0%) | 92.9 (99.0%) | 83.8 (99.2%) | 44.6 (104.3%) | 89.8 (97.2%) | 98.1 (100.0%) |
| all@24 | 100.0 (100.0%) | 92.6 (98.6%) | 84.1 (99.6%) | 44.5 (104.0%) | 89.6 (97.0%) | 98.2 (100.1%) |

## Ablations (setting S1, chosen by the higher FR+ZH ceiling recovery: {"S1": -60.6, "S2": -61.3})

| arm | EN | DE | RU | HI | FR | ZH | ES | EN held-out | sup RU | max ppl |
|---|---|---|---|---|---|---|---|---|---|---|
| RPW-S1 | 0.0 | 0.2 | 0.2 | 0.1 | 0.4 | 0.6 | 0.2 | 9.1 | 97.1 | ×1.002 |
| A1_word-S1 | 80.2 | 15.8 | 12.4 | 2.1 | 25.4 | 38.1 | 14.1 | 86.4 | 99.5 | ×1.020 |
| A2_allblocks-S1 | 0.1 | 0.5 | 0.1 | 0.1 | 0.2 | 0.1 | 0.4 | 9.2 | 95.0 | ×1.001 |
| A3_onepos-S1 | 1.0 | 0.1 | 0.8 | 0.4 | 0.4 | 1.6 | 0.2 | 12.1 | 95.5 | ×1.000 |
| A4_t20-S1 | 0.1 | 0.1 | 0.1 | 0.2 | 0.6 | 0.2 | 0.4 | 8.8 | 97.5 | ×1.003 |

## Free generation (greedy, 12 new tokens, 200 changed-fact items per language)

Exact match after lowercasing and stripping punctuation against the gold label and its labels.json aliases; target script = share of outputs written in the target language's script.

| arm | EN EM / script | DE EM / script | RU EM / script | HI EM / script | FR EM / script | ZH EM / script |
|---|---|---|---|---|---|---|
| W0 | 93.0 / 81.0 | 39.0 / 81.0 | 19.0 / 15.0 | 12.0 / 25.0 | 59.0 / 81.0 | 58.0 / 70.5 |
| RPW-S1 | 5.0 / 81.0 | 3.5 / 81.0 | 4.0 / 72.0 | 0.0 / 50.0 | 2.0 / 81.0 | 7.5 / 86.0 |

## JA, AR, KO closed book (report only; no teacher qualification)

| arm | JA | AR | KO | fid JA | fid AR | fid KO |
|---|---|---|---|---|---|---|
| W0 | 12.0 [9.1, 15.1] | 9.2 [6.9, 11.8] | 8.2 [5.9, 10.9] | 53.1 | 16.0 | 41.8 |
| RPW-S1 | 0.2 [0.0, 0.6] | 0.4 [0.0, 1.0] | 0.5 [0.0, 1.2] | 79.7 | 99.3 | 88.0 |

## Mechanism check: cos(arm closed − parent closed, teacher − parent closed), final prompt position

| arm | q | b0 | b4 | b8 | b12 | b16 | b20 | b22 | b23 | b24 | b25 | b26 | b27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W0 | EN | -0.05 | -0.17 | 0.18 | 0.04 | 0.06 | 0.24 | 0.30 | 0.33 | 0.38 | 0.38 | 0.38 | 0.40 |
| W0 | RU | -0.03 | -0.13 | 0.09 | 0.01 | 0.29 | 0.30 | 0.30 | 0.35 | 0.41 | 0.41 | 0.40 | 0.45 |
| RPW-S1 | EN | -0.04 | 0.04 | 0.33 | 0.17 | 0.42 | 0.75 | 0.80 | 0.77 | 0.81 | 0.82 | 0.81 | 0.76 |
| RPW-S1 | RU | -0.05 | 0.05 | 0.20 | 0.09 | 0.21 | 0.60 | 0.64 | 0.60 | 0.67 | 0.66 | 0.64 | 0.64 |
| RPW-S2 | EN | 0.09 | 0.34 | 0.41 | 0.17 | 0.47 | 0.77 | 0.80 | 0.77 | 0.81 | 0.82 | 0.81 | 0.73 |
| RPW-S2 | RU | 0.07 | 0.43 | 0.40 | 0.23 | 0.57 | 0.76 | 0.76 | 0.71 | 0.76 | 0.75 | 0.73 | 0.73 |

## Training (per state: steps, seconds per step, first → last logged loss terms)

| arm | state | steps | s/step | loss | L_read | KL bg | KL sup | CE (EN answer, logged) | dropped items |
|---|---|---|---|---|---|---|---|---|---|
| RPW-S1 | P1A | 150 | 0.49 | 0.157 → 0.0407 | 0.157 → 0.035 | 0 → 0.00643 | 0 → 0.0503 | 2.35 → 2.07 | {} |
| RPW-S1 | P1B | 150 | 0.49 | 0.161 → 0.043 | 0.161 → 0.0365 | 0 → 0.00565 | 0 → 0.0599 | 2.81 → 2.14 | {} |
| RPW-S1 | P2A | 150 | 0.50 | 0.162 → 0.0428 | 0.162 → 0.0351 | 0 → 0.0115 | 0 → 0.0648 | 2.35 → 1.96 | {} |
| RPW-S1 | P2B | 150 | 0.49 | 0.161 → 0.0349 | 0.161 → 0.0328 | 0 → 0.00523 | 0 → 0.0152 | 2.41 → 1.84 | {} |
| RPW-S2 | P1A | 300 | 0.48 | 0.162 → 0.035 | 0.162 → 0.0331 | 0 → 0.012 | 0 → 0.00677 | 2.19 → 1.87 | {} |
| RPW-S2 | P1B | 300 | 0.48 | 0.154 → 0.0418 | 0.154 → 0.0334 | 0 → 0.00507 | 0 → 0.0788 | 2.03 → 2.1 | {} |
| RPW-S2 | P2A | 300 | 0.48 | 0.156 → 0.0473 | 0.156 → 0.034 | 0 → 0.0104 | 0 → 0.123 | 2.82 → 2.04 | {} |
| RPW-S2 | P2B | 300 | 0.48 | 0.145 → 0.0332 | 0.145 → 0.0312 | 0 → 0.00699 | 0 → 0.0126 | 2.89 → 2.12 | {} |
| OCD-S1 | P1A | 150 | 0.52 | 2.06 → 0.19 | – | 0 → 0.021 | 0 → 0.054 | 2.35 → 0.265 | {} |
| OCD-S1 | P1B | 150 | 0.52 | 2.52 → 0.143 | – | 0 → 0.0175 | 0 → 0.0443 | 2.81 → 0.217 | {} |
| OCD-S1 | P2A | 150 | 0.52 | 2.11 → 0.256 | – | 0 → 0.0229 | 0 → 0.0616 | 2.35 → 0.282 | {} |
| OCD-S1 | P2B | 150 | 0.52 | 2.1 → 0.233 | – | 0 → 0.012 | 0 → 0.012 | 2.41 → 0.297 | {} |
| DCD-S1 | P1A | 150 | 0.53 | 2.4 → 0.363 | – | 0 → 0.0168 | 0 → 0.044 | 2.35 → 0.111 | {} |
| DCD-S1 | P1B | 150 | 0.53 | 2.86 → 0.478 | – | 0 → 0.0148 | 0 → 0.0372 | 2.81 → 0.311 | {} |
| DCD-S1 | P2A | 150 | 0.53 | 2.45 → 0.416 | – | 0 → 0.0193 | 0 → 0.0382 | 2.35 → 0.177 | {} |
| DCD-S1 | P2B | 150 | 0.53 | 2.44 → 0.345 | – | 0 → 0.0131 | 0 → 0.0139 | 2.41 → 0.159 | {} |
| LEG-S1 | P1A | 150 | 0.29 | 3.87 → 0.507 | – | – | – | 2.35 → 0.0799 | {} |
| LEG-S1 | P1B | 150 | 0.29 | 4.33 → 0.51 | – | – | – | 2.81 → 0.165 | {} |
| LEG-S1 | P2A | 150 | 0.29 | 3.79 → 0.553 | – | – | – | 2.35 → 0.216 | {} |
| LEG-S1 | P2B | 150 | 0.29 | 3.86 → 0.511 | – | – | – | 2.41 → 0.14 | {} |
| OCD-S2 | P1A | 300 | 0.51 | 2.04 → 0.0779 | – | 0 → 0.0139 | 0 → 0.00704 | 2.19 → 0.123 | {} |
| OCD-S2 | P1B | 300 | 0.51 | 1.71 → 0.0665 | – | 0 → 0.0123 | 0 → 0.0729 | 2.03 → 0.0776 | {} |
| OCD-S2 | P2A | 300 | 0.51 | 2.09 → 0.0818 | – | 0 → 0.0153 | 0 → 0.0766 | 2.82 → 0.141 | {} |
| OCD-S2 | P2B | 300 | 0.51 | 1.78 → 0.0665 | – | 0 → 0.0228 | 0 → 0.00985 | 2.89 → 0.13 | {} |
| DCD-S2 | P1A | 300 | 0.52 | 2.37 → 0.313 | – | 0 → 0.0105 | 0 → 0.0251 | 2.19 → 0.155 | {} |
| DCD-S2 | P1B | 300 | 0.52 | 2.03 → 0.295 | – | 0 → 0.0135 | 0 → 0.0542 | 2.03 → 0.054 | {} |
| DCD-S2 | P2A | 300 | 0.52 | 2.41 → 0.28 | – | 0 → 0.0113 | 0 → 0.042 | 2.82 → 0.127 | {} |
| DCD-S2 | P2B | 300 | 0.53 | 2.1 → 0.302 | – | 0 → 0.0138 | 0 → 0.0588 | 2.89 → 0.193 | {} |
| A1_word-S1 | P1A | 150 | 0.50 | 2.51 → 0.189 | 0.157 → 0.0825 | 0 → 0.0242 | 0 → 0.066 | 2.35 → 0.0978 | {} |
| A1_word-S1 | P1B | 150 | 0.50 | 2.97 → 0.257 | 0.161 → 0.0847 | 0 → 0.0172 | 0 → 0.0428 | 2.81 → 0.166 | {} |
| A1_word-S1 | P2A | 150 | 0.50 | 2.51 → 0.363 | 0.162 → 0.0848 | 0 → 0.0277 | 0 → 0.0219 | 2.35 → 0.273 | {} |
| A1_word-S1 | P2B | 150 | 0.50 | 2.57 → 0.231 | 0.161 → 0.0928 | 0 → 0.0139 | 0 → 0.00887 | 2.41 → 0.136 | {} |
| A2_allblocks-S1 | P1A | 150 | 0.53 | 0.157 → 0.0406 | 0.157 → 0.0348 | 0 → 0.00649 | 0 → 0.0518 | 2.35 → 1.96 | {} |
| A2_allblocks-S1 | P1B | 150 | 0.53 | 0.161 → 0.0435 | 0.161 → 0.0353 | 0 → 0.00715 | 0 → 0.0743 | 2.81 → 2.3 | {} |
| A2_allblocks-S1 | P2A | 150 | 0.53 | 0.162 → 0.0471 | 0.162 → 0.0353 | 0 → 0.011 | 0 → 0.107 | 2.35 → 1.91 | {} |
| A2_allblocks-S1 | P2B | 150 | 0.53 | 0.161 → 0.0355 | 0.161 → 0.033 | 0 → 0.00678 | 0 → 0.0188 | 2.41 → 1.75 | {} |
| A3_onepos-S1 | P1A | 150 | 0.50 | 0.32 → 0.089 | 0.32 → 0.0826 | 0 → 0.00418 | 0 → 0.0597 | 2.35 → 1.94 | {} |
| A3_onepos-S1 | P1B | 150 | 0.51 | 0.35 → 0.085 | 0.35 → 0.0807 | 0 → 0.00414 | 0 → 0.0382 | 2.81 → 1.81 | {} |
| A3_onepos-S1 | P2A | 150 | 0.50 | 0.328 → 0.0843 | 0.328 → 0.08 | 0 → 0.00631 | 0 → 0.0362 | 2.35 → 1.7 | {} |
| A3_onepos-S1 | P2B | 150 | 0.50 | 0.329 → 0.0683 | 0.329 → 0.0666 | 0 → 0.00472 | 0 → 0.0114 | 2.41 → 1.9 | {} |
| A4_t20-S1 | P1A | 150 | 0.46 | 0.151 → 0.0233 | 0.151 → 0.0191 | 0 → 0.00577 | 0 → 0.0362 | 2.35 → 2.16 | {} |
| A4_t20-S1 | P1B | 150 | 0.46 | 0.143 → 0.026 | 0.143 → 0.0209 | 0 → 0.00432 | 0 → 0.0467 | 2.81 → 2.65 | {} |
| A4_t20-S1 | P2A | 150 | 0.46 | 0.151 → 0.0252 | 0.151 → 0.0182 | 0 → 0.0109 | 0 → 0.0591 | 2.35 → 2.01 | {} |
| A4_t20-S1 | P2B | 150 | 0.47 | 0.149 → 0.0191 | 0.149 → 0.0176 | 0 → 0.00644 | 0 → 0.00886 | 2.41 → 2.16 | {} |

S2 teacher labels (parent argmax over the question-language pool with the English fact in the prompt): agreement with the gold label, logged only: P1A DE 92.6% (n=1060), RU 82.9% (n=1133); P1B DE 93.2% (n=1060), RU 82.7% (n=1133); P2A DE 92.3% (n=1067), RU 83.4% (n=1123); P2B DE 91.9% (n=1067), RU 83.4% (n=1123)

LEG descriptions (parent, five-shot, greedy; fallbacks counted):

- hq_country: `the country where {E} is headquartered` | `the country where {E}'s headquarters is located` | `the country where {E} is based` | `the country where {E}'s headquarters are located` (fallbacks 0)
- founding_city: `the city where {E} was founded` | `the city where {E} was established` | `the city where {E} began` | `the city where {E} was founded` (fallbacks 1)
- founding_year: `the year {E} was founded` | `the year {E} was established` | `the year when {E} began operating` | `the year when {E} started` (fallbacks 0)
- sport: `the sport that {E} sponsors` | `the sport that receives sponsorship from {E}` | `the sport that {E} backs as a sponsor` | `the sport that {E} sponsors` (fallbacks 1)
- logo_color: `the colour of the logo of {E}` | `the colour that {E} uses for its logo` | `the brand colour of {E}` | `the colour that appears on {E}'s logo` (fallbacks 0)
- mascot: `the mascot of {E}` | `the animal that {E} uses as its mascot` | `the mascot animal of {E}` | `the animal that is the mascot of {E}` (fallbacks 1)

## Figures

![F1_closed_S1.png](figures/rpw/F1_closed_S1.png)
![F1_closed_S2.png](figures/rpw/F1_closed_S2.png)
![F2_recovery.png](figures/rpw/F2_recovery.png)
![F3_P0.png](figures/rpw/F3_P0.png)
![F4_mechanism.png](figures/rpw/F4_mechanism.png)

## Findings (from the numbers above)

- P0: writing the teacher's block-24 states at the RPW positions recovers DE 99.0%, RU 99.2%, FR 97.2%, ZH 100.0% of the teacher's gain (G0 PASS).
- RPW-S1 vs W0, closed paired: EN 83.9 → 0.0 (ceiling 99.9); DE 19.0 → 0.2 (ceiling 85.5); RU 15.9 → 0.2 (ceiling 74.5); HI 5.5 → 0.1 (ceiling 25.6); FR 29.6 → 0.4 (ceiling 84.6); ZH 39.5 → 0.6 (ceiling 96.6); ES 17.6 → 0.2 (ceiling 76.1)
- RPW-S2 vs W0, closed paired: EN 83.9 → 0.2 (ceiling 99.9); DE 19.0 → 0.2 (ceiling 85.5); RU 15.9 → 0.8 (ceiling 74.5); HI 5.5 → 0.0 (ceiling 25.6); FR 29.6 → 0.0 (ceiling 84.6); ZH 39.5 → 0.2 (ceiling 96.6); ES 17.6 → 0.0 (ceiling 76.1)
- S1: G1 fail, G2 fail, G3 fail, G4 fail.
- S2: G1 fail, G2 fail, G3 fail, G4 fail.
- OCD-S1 closed paired (W0 → arm): DE 19.0 → 18.8; RU 15.9 → 18.1; FR 29.6 → 28.6; ZH 39.5 → 39.0; ES 17.6 → 17.8; EN held-out 89.2; fidelity DE 90.1, RU 44.0, FR 83.8, ZH 91.5.
- DCD-S1 closed paired (W0 → arm): DE 19.0 → 18.9; RU 15.9 → 16.0; FR 29.6 → 28.5; ZH 39.5 → 41.0; ES 17.6 → 19.8; EN held-out 91.0; fidelity DE 93.2, RU 58.7, FR 83.9, ZH 92.7.
- LEG-S1 closed paired (W0 → arm): DE 19.0 → 15.0; RU 15.9 → 14.1; FR 29.6 → 25.4; ZH 39.5 → 35.6; ES 17.6 → 13.6; EN held-out 87.7; fidelity DE 65.7, RU 32.7, FR 75.9, ZH 93.0.
- OCD-S2 closed paired (W0 → arm): DE 19.0 → 60.1; RU 15.9 → 54.9; FR 29.6 → 59.5; ZH 39.5 → 61.6; ES 17.6 → 41.8; EN held-out 97.8; fidelity DE 72.4, RU 36.3, FR 57.8, ZH 76.3.
- DCD-S2 closed paired (W0 → arm): DE 19.0 → 58.4; RU 15.9 → 51.2; FR 29.6 → 54.9; ZH 39.5 → 63.6; ES 17.6 → 41.1; EN held-out 96.6; fidelity DE 70.8, RU 37.7, FR 63.0, ZH 84.6.
- A1_word-S1 closed paired (W0 → arm): DE 19.0 → 15.8; RU 15.9 → 12.4; FR 29.6 → 25.4; ZH 39.5 → 38.1; ES 17.6 → 14.1; EN held-out 86.4; fidelity DE 96.1, RU 63.2, FR 85.3, ZH 98.0.
- A2_allblocks-S1 closed paired (W0 → arm): DE 19.0 → 0.5; RU 15.9 → 0.1; FR 29.6 → 0.2; ZH 39.5 → 0.1; ES 17.6 → 0.4; EN held-out 9.2; fidelity DE 100.0, RU 98.1, FR 99.5, ZH 99.8.
- A3_onepos-S1 closed paired (W0 → arm): DE 19.0 → 0.1; RU 15.9 → 0.8; FR 29.6 → 0.4; ZH 39.5 → 1.6; ES 17.6 → 0.2; EN held-out 12.1; fidelity DE 100.0, RU 99.6, FR 100.0, ZH 99.6.
- A4_t20-S1 closed paired (W0 → arm): DE 19.0 → 0.1; RU 15.9 → 0.1; FR 29.6 → 0.6; ZH 39.5 → 0.2; ES 17.6 → 0.4; EN held-out 8.8; fidelity DE 99.7, RU 99.8, FR 99.3, ZH 100.0.
- Mechanism check at block 24 (cosine between what the arm added and the teacher change, final prompt position): W0 EN 0.38, RU 0.41; RPW-S1 EN 0.81, RU 0.67; RPW-S2 EN 0.81, RU 0.76. RPW matches the direction of the teacher change more closely than W0 but answers almost nothing correctly (inferred: it learns the change shared by all facts, not the fact-specific part).
- Verdict: NO-GO.

## Adapters and how to regenerate them

Adapter weights stay on the VM disk until it is deleted and are not copied (owner rule). Each state's sha256 and command are listed below; `--only <arm>` reruns one arm with the same seed and data order.

| arm | state | adapter_model.safetensors sha256 | regenerate |
|---|---|---|---|
| W0 | P1A | `0e84e6815002774689c532a24b8fd0b535267cc7f751f86b301469bb5e95382b` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only W0` |
| W0 | P1B | `29ebadd1e636a7201bf26ed2c26f0b97dca74426a59f64b89de164f468d7c031` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only W0` |
| W0 | P2A | `4ba4fbdd5e903708caa4ab5784111a1898328f1a9e0a3ed822687d9ad11b0b8b` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only W0` |
| W0 | P2B | `700e8ac8a02010a9dc58e0a7e60634de5358859e4fa3818ead3b0ec3cefc0331` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only W0` |
| RPW-S1 | P1A | `5c61e7272e831342647c196163c94ae26427baabfb60076e80d3f813fc0e72d9` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S1` |
| RPW-S1 | P1B | `61b0a34654c7c09d30cd824909dcf457181a646a0104ccd195afc98d49d7c196` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S1` |
| RPW-S1 | P2A | `642037ce449f8b50b48e3af0813ac7f183dad2c62c8c006eded444b0cd6dadef` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S1` |
| RPW-S1 | P2B | `e452ca4afbbea03ac47ed6ee5fc66c42197907e4f826feec99ffe1aa819a9bd3` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S1` |
| RPW-S2 | P1A | `1b0f64a84f35b6e899d0305caa7f1c63e660ef6b171593563ee25d80ea170401` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S2` |
| RPW-S2 | P1B | `09abe00b807f86d3cef59036130e391181fdd2b09248ff3c30787e838d738e37` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S2` |
| RPW-S2 | P2A | `68518f2baa47aad11824bd6ec16940a494b9edbd204c7631c6a15e843320c1c8` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S2` |
| RPW-S2 | P2B | `3bf1b0252a62ae1faf259adcf40bf3eee7688b78df02793bd85d166cb6809ca9` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only RPW-S2` |
| OCD-S1 | P1A | `88c548f738542b66659671c761ac444e2db738df762e94e49d6568ec5554a158` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S1` |
| OCD-S1 | P1B | `ddea3339cc153044e77a956ac102bc8389d438a7d82b88de39e753d5dabddcce` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S1` |
| OCD-S1 | P2A | `13c32b7f39c658401274b1d71563d66016a73ac4a7cbe6975b04b9d4c8a87154` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S1` |
| OCD-S1 | P2B | `fdedfec99f3755d04603bb68c54a6d18b9501330adc121b75815b12d6eba03d6` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S1` |
| DCD-S1 | P1A | `43f544f97a8d9c1d12c67bd63bce18ea54e3ebb175918c592a3cd42dbc5d2f88` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S1` |
| DCD-S1 | P1B | `ab6c1fc3ed4dfe7fdcfa65c18d72be36d741f69c403fdf1b0185f69161255e48` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S1` |
| DCD-S1 | P2A | `0df54279cf775e989b0f65a510e89ca6e4c1c2ed1ae83f04b7e4e0fa786aa69f` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S1` |
| DCD-S1 | P2B | `3a63f55787f6409b7c9428101d270e9c680fd7ea73f533a4e9b5176289a8ee65` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S1` |
| LEG-S1 | P1A | `336dc3789cbf17b22d3dd412423195998922e49971273ff231cc553c373b268e` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only LEG-S1` |
| LEG-S1 | P1B | `06fb18c6e8d991453f53b8498060ca4eafff0b198ae67ec53cecd208caabb5f9` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only LEG-S1` |
| LEG-S1 | P2A | `facadf7880b139620da28f25693c4bcc2999ab4fe1fa139800970488a4cd1c4c` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only LEG-S1` |
| LEG-S1 | P2B | `f75f5bf0255dccb359f89283e8f5615273b12f78de72ef51e3962cd5e96f5970` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only LEG-S1` |
| OCD-S2 | P1A | `6b22d01e1c751502b5b7173d24631be9cd589d95d226dbf89ab0ba51eecf0f27` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S2` |
| OCD-S2 | P1B | `63e810401e25901d910f2ed3dac195752155b08df259430a8f32fee1dc97c23c` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S2` |
| OCD-S2 | P2A | `6aed1db394f25325c620919da2872d9e6469c503fdbba89ba137a5923aa97ae0` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S2` |
| OCD-S2 | P2B | `a141619eaaf35ac3c2a122e56798fc560cbac591f4f011d00d8eecfce6057507` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only OCD-S2` |
| DCD-S2 | P1A | `129351d43c83c6977828afc54a6ebdb8ccf7472c51e5c3b8a7551f0690ea6ae6` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S2` |
| DCD-S2 | P1B | `4e46752fdacb093244a57032e1175ce394d9ea7ff95aec528761e1bd59bf0c51` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S2` |
| DCD-S2 | P2A | `4c6ef6fb6ed33fdef3aaf4e05af48ca54a8deffe75edc456b1b65c3fd3af93ae` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S2` |
| DCD-S2 | P2B | `1d239e5c2cdcaa83dea4c771588b19ad6457a579fb3dc887cc283f7d0b72f2dc` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only DCD-S2` |
| A1_word-S1 | P1A | `4f5a49bf71570cc89c6495ac97a2f7ec3506ba202ca56904722cbbe2b321b635` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A1_word-S1` |
| A1_word-S1 | P1B | `9ea943180c5f021ccabf4eea15a0e9ff5e186106377abc7efbc404d849545c1f` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A1_word-S1` |
| A1_word-S1 | P2A | `2ca7528d5040d624188644922ab582108d10009425aad391f28feda288dd33c3` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A1_word-S1` |
| A1_word-S1 | P2B | `fce4f4529d9388aa2ef2470d9e6bb84a699996f1e1a3c8cb0a99b08c8c9cc013` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A1_word-S1` |
| A2_allblocks-S1 | P1A | `9f0c2713dc033b23792892694eaef8da7f5e062f475ed6ac7226b26670861012` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A2_allblocks-S1` |
| A2_allblocks-S1 | P1B | `bec41ad7070fd558824081910ab2348ccbb4893148992a5ebeb710711c8ca9de` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A2_allblocks-S1` |
| A2_allblocks-S1 | P2A | `f9872c19a355ab36d09080c4e048720f02cdce844fff9eed75e163b4877e1900` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A2_allblocks-S1` |
| A2_allblocks-S1 | P2B | `8977f6d842706be6bd69f8bc998c7c0bb3f3e17a993e9e161530d625e923a51e` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A2_allblocks-S1` |
| A3_onepos-S1 | P1A | `9b634fc91a397048d982cd7c817a96969efa7cf77040dbd3a93a8ed71608f229` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A3_onepos-S1` |
| A3_onepos-S1 | P1B | `4bf218900c75dab97265bc3f198cb6461d70ece606a17bb966a2b554836b8dd2` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A3_onepos-S1` |
| A3_onepos-S1 | P2A | `c91fef258c812ba29cfb0ccdf6b577bc4a5e9bd6b99e6143073ec71ae2fd13be` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A3_onepos-S1` |
| A3_onepos-S1 | P2B | `a2909980d3c3914a25f926e85e68ab665467c5443004f84f3e351f3738e6666f` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A3_onepos-S1` |
| A4_t20-S1 | P1A | `80d6e0574eb7129715d88d8e923040a2ccb7adf04db214306604147be9dce53e` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A4_t20-S1` |
| A4_t20-S1 | P1B | `5d17729cee894b6f6d9562c1b8a445fe776c1d94574c24d77ed378fee9f3d1d5` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A4_t20-S1` |
| A4_t20-S1 | P2A | `af977773534f2e8e37107908667d1bae2d012a1880c71087fe8fd30052c944b4` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A4_t20-S1` |
| A4_t20-S1 | P2B | `d9dac4bbab4263db0178bca9d2ce1e7758682b3c43a93d3df6c16923a8197d0d` | `python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only A4_t20-S1` |

Regenerate (VM, repo root, commit in `code`): `python scripts/xl_rpw_gpu.py --run runs/rpw --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json --max-minutes 330 [--only <arm>]`. Code hash: `e04e45459dae`.
