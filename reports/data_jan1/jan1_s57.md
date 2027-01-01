## 5. Mechanism numbers already computed
**5.1 D2** (world-A state, test entities; layer chosen on dev as max rescue − flip with flip ≤ 5%; ✗ = no layer met it, best shown). found = F4 right (paired, non-EN mean); unsaid = found ∧ F3 wrong, share of F3 failures; cell = net rescue [95% CI] / flip @ layer, %; net = rescue − placebo on unsaid items, flip = correct items broken. Cells: Qwen \| Llama.

| arm | found | unsaid share | transplant | entity_read | lu_say | steer |
|---|---|---|---|---|---|---|
| T1 | 72 \| 82 | 60 [57, 64] \| 72 [67, 76] | 1 [0, 2] / 0 @L0 \| 0 [0, 0] / 0 @L0 | 1 [-6, 8] / 5 @L12 \| 5 [0, 11] / 2 @L4 | 4 [-3, 9] / 17 @L26×2✗ \| 6 [-1, 14] / 5 @L22×1 | 3 [-1, 7] / 3 @L19 \| 5 [-1, 11] / 5 @L28✗ |
| T7 | 82 \| 92 | 69 [65, 74] \| 87 [83, 91] | 1 [0, 2] / 1 @L16 \| -0 [-3, 2] / 0 @L12 | 4 [0, 10] / 2 @L2 \| 10 [2, 19] / 1 @L2 | 3 [-3, 9] / 4 @L24×1 \| -8 [-16, 0] / 4 @L24×1 | -5 [-10, -1] / 5 @L27 \| -1 [-6, 3] / 3 @L24 |
| T3 (EN q.) | 48 \| 76 | 34 [25, 43] \| 65 [54, 76] | -3 [-22, 17] / 10 @L22 \| -6 [-19, 0] / 0 @L0 | 11 [0, 29] / 11 @L2 \| 11 [0, 33] / 0 @L0 | 11 [0, 28] / 7 @L26×1 \| 25 [6, 50] / 2 @L30×1 | 0 [-17, 17] / 10 @L19✗ \| -12 [-31, 0] / 8 @L26✗ |
| teacher | 99 \| 98 | 100 [100, 100] \| 98 [94, 100] | -1 [-2, 0] / 0 @L12 \| 0 [0, 0] / 0 @L2 | -3 [-7, -1] / 0 @L4 \| 7 [0, 20] / 0 @L14 | -2 [-6, 2] / 3 @L26×1 \| 0 [0, 0] / 3 @L30×1 | 12 [5, 20] / 2 @L21 \| -6 [-17, 0] / 4 @L30 |
| native | n 136 unsaid \| n 136 unsaid | – \| – | -1 [-5, 3] / 21 @L12✗ \| 4 [1, 9] / 13 @L2✗ | 4 [-12, 25] / 0 @L0 \| 0 [0, 0] / 0 @L0 | 14 [5, 24] / 18 @L26×1✗ \| 5 [-3, 14] / 19 @L30×1✗ | 3 [-3, 9] / 4 @L19 \| -5 [-11, 1] / 13 @L24 |

T1 net rescue per language, % (n unsaid test items). Cells: Qwen \| Llama.

| test | DE | RU | HI | ZH | AS | UR |
|---|---|---|---|---|---|---|
| transplant | 5 (25) \| 0 (22) | 0 (47) \| 0 (25) | 0 (51) \| 0 (31) | 0 (21) \| 0 (25) | 0 (32) \| 0 (16) | 0 (52) \| 0 (38) |
| entity_read | 6 (18) \| 0 (17) | 9 (36) \| 7 (15) | -10 (33) \| 0 (13) | 0 (1) \| 0 (5) | 9 (25) \| 0 (10) | 0 (46) \| 4 (26) |
| lu_say | 23 (25) \| 8 (22) | 12 (47) \| 15 (25) | 0 (51) \| -7 (31) | 0 (21) \| 18 (25) | 10 (32) \| 0 (16) | 0 (52) \| 3 (38) |
| steer | 11 (25) \| 5 (22) | 4 (47) \| 0 (25) | 0 (51) \| 14 (31) | -5 (21) \| 16 (25) | 2 (32) \| -6 (16) | 2 (52) \| -3 (38) |

**5.2 M1 conversion** (pool-restricted logit lens, final position, world A, F3 items; native = parent on mLAMA facts it knows, no AS). Cell = median block where the EN form first is top-1 / % items whose target form is ever top-1 / median target rank at the last block. Last col = % items top-1 at the last block, target form vs EN form (T1). n = 100 items per language (AS 62; native 200). Cells: Qwen (28 blocks) \| Llama (32). Llama native: not available (l8-core did not run M1 on the parent).

| ℓ | native | T1 | T7 | T1 last block: tgt vs EN top-1 |
|---|---|---|---|---|
| EN | 13/96/0 \| – | 9/99/0 \| 9/100/0 | 9/99/0 \| 9/100/0 | 98 vs 98 \| 99 vs 99 |
| DE | 21/92/0 \| – | 7/91/0 \| 10/92/0 | 7/100/0 \| 7/98/0 | 66 vs 82 \| 74 vs 94 |
| TR | 13/68/2 \| – | 6/76/1 \| 8/94/0 | 7/83/0 \| 9/94/0 | 46 vs 61 \| 72 vs 83 |
| RU | 14/76/0 \| – | 14/88/0 \| 12/95/0 | 11/98/0 \| 8/99/0 | 65 vs 88 \| 77 vs 93 |
| HI | 8/93/0 \| – | 13/88/2 \| 8/99/0 | 10/98/0 \| 9/99/0 | 44 vs 83 \| 58 vs 90 |
| ZH | 13/84/0 \| – | 7/94/0 \| 7/97/0 | 7/97/0 \| 8/100/0 | 79 vs 93 \| 75 vs 95 |
| AS | – \| – | 7/84/0 \| 9/100/0 | 7/95/0 \| 12/100/0 | 52 vs 79 \| 98 vs 92 |

**5.3 Fact clustering (D4, M4)**: final-position states of one fact asked in EN, DE, RU, HI, ZH, AS; diff = s_fact − s_lang per block (> 0 = groups by fact). Peak and value at the Part G bridge peak (Qwen 14, Llama 10). Concept = % items nearest the gold value's language-free centroid at the bridge peak (G5e; chance ≈ 1 / pool size, 5–12%); native: not available (mLAMA golds have no pool centroid). Δ = difference of diff at the bridge vs the reference arm [95% CI]. Cells: Qwen \| Llama.

| arm | peak diff @ block | diff at bridge | concept (EN / non-EN) | Δ at bridge |
|---|---|---|---|---|
| native | -0.22 @13 \| -0.21 @22 | -0.24 \| -0.23 | – \| – | – \| – |
| T1 (vs parent) | +0.57 @23 \| +0.79 @23 | -0.51 \| -0.86 | 9 / 9 \| 10 / 10 | -0.21 [-0.22, -0.19] \| -0.58 [-0.60, -0.57] |
| T7 (vs T1) | +0.50 @23 \| +0.43 @23 | -0.80 \| -0.87 | 10 / 10 \| 10 / 10 | -0.29 [-0.30, -0.28] \| -0.01 [-0.01, -0.00] |
| T3 (vs T1) | +0.43 @23 \| +0.78 @22 | -0.18 \| -0.81 | 8 / 8 \| 7 / 8 | 0.33 [0.31, 0.36] \| 0.05 [0.05, 0.06] |

**5.4 M7 deactivation** (LAPE neurons of the arm's training language set to 0; F3 paired, world A, 50 entities; control = 3 random neuron sets of equal size and layer profile, present for every run): points; net = drop − random drop [95% CI]. Cells: Qwen \| Llama.

| arm | neurons off (n) | base F3 | drop | random drop | net | largest per-language net |
|---|---|---|---|---|---|---|
| T1 | EN (891 \| 229) | 58 \| 75 | -2.1 \| -8.5 | -0.4 \| -0.2 | -1.7 [-3.1, -0.3] \| -8.2 [-10.7, -5.9] | DE -5, TR -2, ZH -2 \| TR -16, ZH -15, DE -15 |
| T3 | RU (460 \| 632) | 49 \| 77 | -1.3 \| -0.3 | -0.0 \| +0.0 | -1.3 [-2.7, +0.1] \| -0.4 [-1.7, +0.9] | RU -7, DE -4, AS -2 \| EN -2, HI -2, RU +0 |

**M7 overlap** (ΔW share on ℓ-LAPE neurons of the arm's top-1% changed neurons ÷ layer-matched random share, 1 = chance), values in the order EN/DE/TR/RU/HI/ZH/AS:
- Qwen-7B: T1 0.94/0.99/1.00/1.00/1.01/0.94/1.03; T7 0.94/0.90/0.98/0.93/0.99/0.94/1.00; T3 0.95/0.98/0.99/0.93/0.99/0.95/0.99; T10-all 0.95/0.95/0.95/0.99/0.90/0.93/0.94; T7HI 0.94/0.91/0.98/0.98/1.00/0.95/1.00; MEMIT 0.60/0.54/0.93/0.61/0.73/2.04/0.88; AlphaEdit 0.80/0.66/0.85/0.79/0.76/1.11/0.82.
- Llama-8B: T3 0.92/0.99/0.99/0.93/1.01/0.97/1.00; T10-all 0.92/0.95/0.96/0.96/0.96/0.98/0.96; T7HI 0.97/0.93/0.99/0.98/1.00/0.99/1.01. Llama T1 / T7 per language: not available (l8-core's M7-overlap ran with 'nothing to compare'); Llama T1 EN only (H8): 0.93 [0.90, 0.97].

**5.5 Where the weights change.** M8 (keep ΔW only in blocks ≥ k): k90 = deepest cut keeping ≥ 90% of EN F3 (H4; 0 = every block needed); lower = smallest k at which ΔW in blocks < k alone keeps ≥ 90%. Cells: Qwen \| Llama. T1 0/28 (lower 28) \| 0/32 (lower 23); T7 4/28 (lower 24) \| 0/32 (lower 23). T3: M8 not run.
- ΔW share of ‖ΔW‖²_F per depth third, bottom/middle/top %, one state, no CI: T1 42/23/35 \| 34/30/36; T7 48/24/28 \| 32/35/33; T3 41/27/31 \| 36/35/29.
- T9 bands, Qwen only (LoRA on one third, same steps as T1), paired F3 P1 %, T1/T9a bottom/T9b middle/T9c top: EN 91/77/64/68; RU 39/28/14/7; HI 20/12/3/6; ZH 62/48/26/16 (CIs in DX7). Llama T9: not run (cut for budget, 31 Dec).

**5.6 M10** (checkpoints every 20 steps, 100 facts, paired). EN90 = first step with EN F3 ≥ 90%; ES = non-EN effect share (non-EN Δ ÷ EN Δ, %), peak step / peak / final; H18 = peak − final, as run and post-hoc (from the first step where EN has learned); LPI = mean over DE RU HI ZH AS of log P(ℓ) − log P(EN) on F3, first → last checkpoint, and the first step where it is < 0. Cells: Qwen \| Llama.

| arm | EN90 | ES peak @step / final | H18 as run | H18 post-hoc | LPI first → last (first < 0) |
|---|---|---|---|---|---|
| T1 | 140 \| 140 | 230 @20 / 53 \| 83 @60 / 61 | 176.3 [5.0, 1081.7] \| 22.4 [13.5, 203.0] | 13.6 [4.5, 25.7] \| 22.4 [13.2, 32.7] | -0.2 → -7.1 (20) \| +1.0 → -3.7 (60) |
| T7 | 220 \| 140 | 94 @60 / 74 \| 116 @40 / 88 | 19.8 [8.8, 1553.9] \| 27.9 [3.9, 128.9] | 8.5 [6.8, 15.4] \| 5.2 [2.9, 11.6] | +5.0 → +2.8 (never) \| +4.3 → +4.0 (never) |

**5.7 H11 (ECLeKTic, parent).** Found share among F3 failures (found = EN answer ranked first of 8; F3 = target answer ranked first), test entities: ECLeKTic 16 [12, 22] vs taught T1 68 [65, 72], difference -52 [-58, -45] → refuted (equivalence margin 10). All entities, point: Qwen 20, Llama 17. Natural one-language facts fail as 'not found'; taught facts fail as 'found, not said'. ECLeKTic LPI asked in ℓ (< 0 = prefers EN), Qwen \| Llama: DE 2.3 \| 5.3; FR 1.1 \| 5.0; ES 3.2 \| 4.6; HI -6.8 \| 0.4; ZH 2.6 \| 1.3 (only HI-Qwen −6.8 [−10.9, −2.8] excludes 0 below).

**5.8 H5** (T3, teacher-normalised (T3: EN÷RU) − (T1: RU÷EN), > 0 = one-way EN hub): -3.8 [-9.6, 2.1] → unclear; Qwen -4.4 [-13.4, 4.4], Llama -3.2 [-11.1, 4.6]. ZH (T4): -5.2 [-12.6, 2.7] \| 12.8 [5.1, 20.6]; HI (T5): -24.7 [-32.7, -17.2] \| -7.4 [-15.1, 0.7].
- H14 partial Mantel (cka_mean, bridge peak, 10,000 permutations, p uncorrected): Qwen L14: genetic r 0.17 (p 0.011), script 0.11 (0.130), family | script 0.16 (0.016), script | family 0.09 (0.173); Llama L10: genetic r 0.24 (p 0.002), script 0.48 (0.000), family | script 0.21 (0.007), script | family 0.47 (0.000). Family survives script in both.
- H17 (bridge width vs T1 teacher-normalised F3): ρ 0.22 [-0.41, 0.72], n 12 → unclear. Width % / tn F3 %, Qwen \| Llama: DE 86/41 \| 81/57; TR 50/23 \| 62/42; RU 82/42 \| 84/58; HI 18/31 \| 59/45; ZH 14/61 \| 94/49; AS 14/36 \| 34/48.

## 7. Geometry (base models, 300 FLORES sentences, 35 languages)
Bridge (Part G1, mean-pooled raw states) = blocks where translation retrieval ≥ 0.5 × that language's own max (can be non-contiguous; EN is the retrieval reference, so none); nearest = nearest other language at the bridge peak (D3). Cells: Qwen (28 blocks) \| Llama (32).

| | EN | DE | FR | ES | TR | RU | HI | UR | ZH | ZH-HANT | AS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| entry–exit | – \| – | 2–25 \| 2–27 | 1–25 \| 2–27 | 1–22 \| 1–28 | 8–21 \| 3–22 | 3–26 \| 2–28 | 10–16 \| 3–21 | 13–21 \| 5–19 | 0–26 \| 1–30 | 1–26 \| 2–30 | 13–21 \| 6–17 |
| width % | – \| – | 86 \| 81 | 89 \| 81 | 79 \| 88 | 50 \| 62 | 82 \| 84 | 18 \| 59 | 18 \| 47 | 14 \| 94 | 89 \| 91 | 14 \| 34 |
| nearest at peak | spa \| fra | ukr \| eng | ind \| eng | ita \| por | mar \| por | spa \| ukr | hun \| rus | hin \| hin | tam \| zho | rus \| zho | srp \| ben |

D3 crossover (model-level; per-language crossover not available: the silhouette is computed over all 35 languages at once): meaning beats language from block 13 \| 5 to 18 \| 16 (sentence mean); last-token states 8–20 \| 4–20.

Natural-experiment pairs: percentile of the pair's CKA distance among all 595 pairs at the bridge peak (0 = closest; Part G2). Qwen's distances are saturated (median pair 0.92, vs Llama 0.21), so its percentiles are coarse. Cells: Qwen \| Llama.

| hin–urd | srp–hrv | zho–zho | rus–ukr | ben–asm | tur–azj | tur–kaz | azj–kaz |
|---|---|---|---|---|---|---|---|
| 31 \| 46 | 7 \| 11 | 72 \| 1 | 23 \| 1 | 46 \| 88 | 92 \| 55 | 53 \| 63 | 85 \| 64 |
