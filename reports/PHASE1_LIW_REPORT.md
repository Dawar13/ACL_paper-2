# Phase 1 (rest): Language-Invariant Writing (LIW), Rungs 0 and 1

Owner instruction 30 Dec 2026. Model Qwen2.5-1.5B-Instruct (rev 989aa79) for Rungs 0-1; Qwen2.5-7B and Llama-3.1-8B for the Rung 0 teacher checks. Decisions and fixed gates: reports/DECISIONS_LOG.md, 30 Dec 01:05 UTC (written before any GPU work). Numbers: P1+P2, held-out phrasings, changed facts, paired accuracy (both worlds right), entity-clustered 95% CI (2,000 draws, seed 270129). Ceiling = the English-fact teacher (B0/B6); ceiling recovery = (arm - W0) / (teacher - W0).

Run status: r0-qwen15 (+ r1-a): DONE; r1-b: DONE; r0-big: DONE.

## Verdict: **NO-GO**

| Gate | Rule (fixed before results) | Result |  |
|---|---|---|---|
| G1 beats OCD-S2 on unseen | LIW - OCD-S2, mean closed paired over FR, ZH, ES, HI >= +10, lower CI > 0 | -21.9 [-25.4, -18.6] | fail |
| G2 answers in the target language | fidelity (length-normalised union) >= 85 in DE, RU, FR, ZH and free-generation target script >= 90 | fidelity DE 95.4, RU 97.4, FR 85.5, ZH 54.9; script DE 100.0, RU 86.4, FR 100.0, ZH 28.6 | fail |
| G3 no damage | EN closed paired >= 90; supplied-fact >= W0 - 2; perplexity <= ×1.10 | EN 67.1; supplied EN 98.9 (W0 99.4), DE 99.6 (W0 93.2), RU 96.0 (W0 83.1), HI 96.8 (W0 80.6); ppl EN ×1.008, DE ×1.028, RU ×1.013, HI ×1.016 | fail |
| G4 cause (invariance) | LIW - BN-S2 on the unseen mean >= +5, lower CI > 0 | -2.4 [-5.1, 0.1] | fail |
| LIW-EN (report only) | language variation is needed if LIW-EN <= W0 + 5 (unseen mean) | LIW-EN - W0 -3.3 [-5.9, -0.9]; LIW - LIW-EN 2.5 [-0.2, 5.3] | needed |

GO = G1 + G2 + G3; STRONG GO = GO + G4. On NO-GO Rung 2 is not run.

## Findings

1. **LIW does not beat OCD-S2; it is below it everywhere.** Unseen mean (FR, ZH, ES, HI) 22.2 vs 44.1 (G1: -21.9 [-25.4, -18.6]); seen DE 46.2 vs 60.1, RU 36.6 vs 55.0; EN 67.1 vs 95.6. On the unseen languages LIW is at W0's level (23.1).
2. **The invariance penalty does what it is meant to inside the model, but it does not carry the fact.** LIW's write at block 24 is far more shared across languages than any other arm's (cos EN-DE 0.65 → 0.85 at the final position, W0 → LIW; shared share 66% → 80%), yet LIW - BN-S2 on the unseen mean is -2.4 [-5.1, 0.1] (G4 fail). A more language-shared write did not transfer to FR, ZH or ES.
3. **Language-faithful targets fix fidelity on the seen languages and cost accuracy.** FT-S2 and BN-S2 answer with the target label almost always (RU fidelity 97.1 / 99.7 vs OCD-S2 66.4), but their closed paired accuracy is lower than OCD-S2's except FT-S2 on DE (61.9 vs 60.1). Distilling only the teacher's choice among target-language answers transfers less than distilling its full distribution.
4. **The bottleneck hurts.** BN-S2 vs FT-S2 (same targets, LoRA in blocks 0..24 instead of all): EN 83.9 → 73.2, DE 61.9 → 48.2, unseen mean 30.1 → 24.6. LIW-noBN vs LIW: EN 67.1 → 79.9, unseen 22.2 → 25.1.
5. **Language variation is needed.** LIW trained on English questions only (LIW-EN) is below W0 on the unseen mean (-3.3 [-5.9, -0.9]).
6. **The A1 control predicted the weak result.** Adding OCD-S2's own write at block 24 into the parent recovers only part of OCD-S2's accuracy (DE 28.0 vs 59.0 for OCD-S2 itself); the shared write is as good as the per-language write (DE 30.0, RU 20.0, unseen 28.9 vs 26.9). Most of what OCD-S2 does is not in the block-24 state at these two positions.
7. **No damage, except English accuracy.** All Rung 1 arms keep the supplied-fact accuracy at or above W0 (LIW RU 96.0 vs W0 83.1) and perplexity within ×1.043. LIW's English closed paired accuracy (67.1) fails G3's 90.
8. **Rung 2 ceilings (measured, not used, since the verdict is NO-GO).** Qwen2.5-7B and Llama-3.1-8B teachers are far stronger than the 1.5B: Llama B0 paired DE 99.2, RU 100.0, HI 94.8; English preference at most 13.4% (Llama) and 39.8% (Qwen 7B, FR).
9. **Not run.** LIW-λ×3 (r1-b ran out of its time cap: needs about 18 min, 22 left with the reserve); Rung 2 (NO-GO).

## Rung 0: assumptions

| Assumption | Result | Decision taken |
|---|---|---|
| A1 one shared write carries the fact into every language | seen (a) own write: DE 28.0, RU 20.5; (b) shared: DE 30.0, RU 20.0. Unseen mean (a) 26.9 vs (b) 28.9. Fidelity (length-normalised, mean) (a) 87.2 vs (b) 85.4 | not PASS (seen within 3 points but fidelity failed); no consequence listed: lambda 1 kept |
| A2 language-faithful targets are accurate (DE, RU >= 80) | DE 92.0, RU 82.0, FR 87.6, ZH 97.0; English preference (summed / norm) DE 33.0/29.5, RU 73.7/50.0, FR 68.7/65.5, ZH 20.8/24.2 | teacher instruction: base |
| A3 the model writes its own training questions (self >= NLLB - 3) | teacher on self-translated questions DE 91.3, RU 79.4 vs NLLB DE 92.0, RU 82.0; kept translations DE 24, RU 13, JA 14, AR 7 | question source: self |
| A4 LIW trains (both losses fall, EN >= 70) | λ=1: task 3.923 → 2.761, invariance peak 1.9537 → 0.0325, EN train acc 12.8 (fail); λ=3: task 3.920 → 2.706, invariance peak 1.6522 → 0.0250, EN train acc 13.6 (fail) | pre-registered lambda = 1; A4: lambda = 1 failed -> 0.3 |
| Regenerated W0 and OCD-S2 match the recorded adapters | sha256 equal to PHASE1_RPW_REPORT: W0 4/4, OCD-S2 4/4; closed paired regenerated vs RPW run: W0 EN 83.9/83.9, DE 19.0/19.0, RU 15.9/15.9; OCD-S2 EN 95.6/95.6, DE 60.1/60.1, RU 55.0/54.9 | regenerated adapters used |

Rung 1 settings from Rung 0: λ = 0.3, invariance supported: True, training questions: self, teacher instruction: base.

Variance split of the write at block 24 (share of the per-fact write energy that is common to the languages):

| Arm | training questions (EN, DE, RU) | eval questions (7 languages) |
|---|---|---|
| OCD-S2 | 84.9% shared | 69.0% shared |
| W0 | 80.7% shared | 65.9% shared |

### Rung 2 ceilings (r0-big, P1, both worlds)

| Model | A2 | English preference (length-norm.) | B0 ceiling | teacher instruction |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | A2 teacher acc DE 99.1, RU 96.9, FR 91.9, ZH 99.5 | English preference DE 13.1, RU 29.4, FR 39.8, ZH 15.1 | B0 paired EN 100.0, DE 98.0, RU 93.5, HI 59.2, FR 83.8, ZH 99.0, ES 85.8 | base |
| Llama-3.1-8B-Instruct | A2 teacher acc DE 100.0, RU 99.9, FR 100.0, ZH 93.3 | English preference DE 2.9, RU 0.0, FR 13.4, ZH 3.6 | B0 paired EN 100.0, DE 99.2, RU 100.0, HI 94.8, FR 97.0, ZH 99.5, ES 91.2 | base |

## Main table: closed book, changed facts, paired accuracy

| Arm | EN | DE | RU | HI | FR | ZH | ES | unseen mean |
|---|---|---|---|---|---|---|---|---|
| teacher (ceiling) | 99.9 | 85.5 | 74.5 | 25.6 | 84.6 | 96.6 | 76.1 | 70.7 |
| W0 | 83.9 [80.8, 86.9] | 19.0 [15.8, 22.4] | 15.9 [12.4, 19.5] | 5.5 [3.6, 7.5] | 29.6 [25.5, 34.0] | 39.5 [35.0, 44.1] | 17.6 [14.8, 20.8] | 23.1 |
| OCD-S2 | 95.6 [94.0, 97.1] | 60.1 [55.9, 64.1] | 55.0 [50.4, 59.4] | 13.4 [10.4, 16.2] | 59.5 [54.9, 63.9] | 61.6 [56.9, 66.1] | 41.8 [37.4, 46.4] | 44.1 |
| FT-S2 | 83.9 [80.8, 86.9] | 61.9 [57.4, 66.1] | 48.8 [44.1, 53.2] | 6.1 [4.1, 8.2] | 39.9 [35.1, 44.2] | 47.8 [42.9, 52.5] | 26.6 [22.6, 30.5] | 30.1 |
| BN-S2 | 73.2 [69.4, 77.0] | 48.2 [43.5, 52.9] | 39.2 [34.9, 44.0] | 3.1 [1.8, 4.6] | 32.2 [27.6, 36.6] | 40.0 [35.6, 44.5] | 23.1 [19.4, 26.9] | 24.6 |
| LIW | 67.1 [62.7, 71.5] | 46.2 [42.0, 50.5] | 36.6 [32.2, 40.9] | 3.2 [1.9, 4.8] | 29.1 [24.8, 33.6] | 34.5 [29.8, 39.5] | 21.9 [18.4, 25.5] | 22.2 |
| LIW-noBN | 79.9 [76.2, 83.5] | 54.5 [50.1, 59.0] | 44.4 [39.8, 48.9] | 5.0 [3.1, 7.0] | 34.9 [30.5, 39.2] | 37.5 [32.8, 42.5] | 22.8 [19.0, 26.5] | 25.1 |
| LIW-EN | 81.0 [77.6, 84.4] | 16.9 [13.6, 20.2] | 10.0 [7.6, 12.6] | 2.6 [1.4, 4.1] | 24.2 [20.4, 28.0] | 36.8 [32.5, 40.9] | 15.2 [12.0, 18.8] | 19.7 |

Ceiling recovery = (arm - W0) / (teacher - W0), %:

| Arm | EN | DE | RU | HI | FR | ZH | ES |
|---|---|---|---|---|---|---|---|
| OCD-S2 | 73.1 | 61.8 | 66.7 | 39.3 | 54.4 | 38.7 | 41.4 |
| FT-S2 | 0.0 | 64.5 | 56.1 | 3.0 | 18.7 | 14.5 | 15.4 |
| BN-S2 | -66.9 | 43.9 | 39.8 | -11.9 | 4.7 | 0.9 | 9.4 |
| LIW | -105.0 | 40.9 | 35.3 | -11.4 | -0.9 | -8.8 | 7.4 |
| LIW-noBN | -25.0 | 53.4 | 48.6 | -2.5 | 9.6 | -3.5 | 8.9 |
| LIW-EN | -18.1 | -3.2 | -10.1 | -14.4 | -9.8 | -4.7 | -4.1 |

Not in the table: LIW-lam3 (time: needs about 18 min, 22 left).

Arms: **W0** plain LoRA, English answers, all blocks (Phase 1 recipe); **OCD-S2** output-level context distillation, full-vocabulary teacher KL, EN+DE+RU questions, all blocks; **FT-S2** language-faithful targets (teacher's choice among target-language answers), all blocks; **BN-S2** language-faithful targets, LoRA in blocks 0..24 only (bottleneck); **LIW** language-faithful targets + bottleneck + invariance penalty (the method); **LIW-noBN** LIW with LoRA in all blocks; **LIW-EN** LIW trained on English questions only (invariance across EN phrasings).

## Fidelity, supplied fact, English held-out, perplexity

Fidelity = on changed-fact items whose target label differs from the English label, the share whose argmax over the union candidate set (target + English labels) is a target label, by length-normalised / summed log-prob.

| Arm | DE | RU | HI | FR | ZH | ES |
|---|---|---|---|---|---|---|
| W0 | 55.9 / 52.2 | 25.0 / 15.9 | 44.9 / 22.2 | 69.2 / 69.0 | 84.8 / 86.2 | 70.8 / 68.6 |
| OCD-S2 | 76.0 / 72.4 | 66.4 / 36.2 | 81.2 / 51.8 | 63.6 / 57.8 | 74.1 / 76.3 | 61.1 / 52.0 |
| FT-S2 | 93.6 / 91.7 | 97.1 / 90.1 | 97.8 / 81.8 | 83.3 / 70.1 | 79.6 / 87.3 | 85.1 / 67.3 |
| BN-S2 | 95.4 / 93.1 | 99.7 / 98.1 | 99.1 / 90.3 | 89.5 / 84.0 | 86.8 / 92.8 | 92.5 / 82.7 |
| LIW | 95.4 / 88.5 | 97.4 / 82.8 | 97.1 / 61.0 | 85.5 / 65.6 | 54.9 / 62.9 | 90.6 / 65.8 |
| LIW-noBN | 93.4 / 85.4 | 94.6 / 71.1 | 94.4 / 50.6 | 75.0 / 53.3 | 56.4 / 63.4 | 81.7 / 51.8 |
| LIW-EN | 67.5 / 43.8 | 39.6 / 2.3 | 79.7 / 19.0 | 53.8 / 29.1 | 10.2 / 9.5 | 64.7 / 25.3 |

| Arm | supplied EN | DE | RU | HI | EN closed acc (item) | ppl EN (max) | DE | RU | HI |
|---|---|---|---|---|---|---|---|---|---|
| W0 | 99.4 [98.6, 99.9] | 93.2 [91.2, 95.1] | 83.1 [79.8, 86.5] | 80.6 [76.9, 83.9] | 89.6 | ×1.034 | ×1.043 | ×1.030 | ×1.040 |
| OCD-S2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 97.8 [96.2, 99.0] | 96.8 [95.2, 98.1] | 97.8 | ×1.014 | ×1.022 | ×1.009 | ×1.004 |
| FT-S2 | 99.5 [98.8, 100.0] | 99.1 [98.2, 99.8] | 95.6 [93.5, 97.5] | 99.6 [99.0, 100.0] | 89.2 | ×1.021 | ×1.040 | ×1.015 | ×1.018 |
| BN-S2 | 99.6 [99.0, 100.0] | 99.5 [99.0, 99.9] | 96.6 [95.0, 98.1] | 99.0 [98.0, 99.8] | 83.8 | ×1.008 | ×1.028 | ×1.014 | ×1.018 |
| LIW | 98.9 [97.9, 99.6] | 99.6 [99.0, 100.0] | 96.0 [94.0, 97.6] | 96.8 [95.2, 98.1] | 80.1 | ×1.008 | ×1.028 | ×1.013 | ×1.016 |
| LIW-noBN | 98.9 [97.9, 99.6] | 98.9 [97.9, 99.8] | 94.8 [92.5, 96.8] | 98.1 [96.9, 99.2] | 85.9 | ×1.016 | ×1.028 | ×1.019 | ×1.018 |
| LIW-EN | 99.6 [99.1, 100.0] | 96.0 [94.1, 97.8] | 89.0 [86.0, 92.1] | 96.5 [94.9, 97.9] | 85.8 | ×1.026 | ×1.043 | ×1.031 | ×1.039 |

## Free generation (greedy, 12 tokens, 200 changed-fact items per language)

Exact match after lowercasing and stripping punctuation (gold label and aliases) / target-script share over outputs that contain letters (year answers have no script; the raw share over all outputs in brackets). DE and FR are Latin script, so the script check cannot tell them from English.

| Arm | EN | DE | RU | HI | FR | ZH |
|---|---|---|---|---|---|---|
| teacher | 100.0 / 100.0 (81.0) | 65.5 / 100.0 (81.0) | 54.5 / 65.4 (53.0) | 14.0 / 18.3 (16.0) | 82.5 / 100.0 (81.0) | 85.0 / 85.2 (69.0) |
| W0 | 93.0 / 100.0 (81.0) | 39.0 / 100.0 (81.0) | 19.0 / 18.5 (15.0) | 12.0 / 30.9 (25.0) | 59.0 / 100.0 (81.0) | 58.0 / 84.4 (70.5) |
| OCD-S2 | 98.5 / 100.0 (81.0) | 61.0 / 100.0 (81.0) | 43.0 / 54.9 (44.5) | 18.5 / 41.2 (34.0) | 68.5 / 100.0 (81.0) | 62.0 / 73.5 (61.0) |
| BN-S2 | 39.5 / 100.0 (81.5) | 21.5 / 100.0 (82.0) | 30.5 / 97.5 (79.5) | 8.0 / 88.7 (74.5) | 23.5 / 100.0 (81.0) | 31.5 / 70.3 (58.0) |
| LIW | 20.0 / 100.0 (93.0) | 7.0 / 100.0 (91.5) | 18.0 / 86.4 (76.0) | 2.5 / 35.8 (34.0) | 14.0 / 100.0 (87.0) | 9.0 / 28.6 (26.5) |

## Mechanism: the write at block 24

Write = arm residual - parent residual after block 24, on the eval prompts (400-fact subset, template 0). cos(EN, l) at the final prompt position / at the entity; shared share = ||mean over languages||² / mean ||w_l||².

| Arm | cos EN-DE | cos EN-RU | cos EN-HI | cos EN-FR | cos EN-ZH | cos EN-ES | shared % (7) | shared % (EN,DE,RU) | shared % (EN+unseen) | ‖w‖ |
|---|---|---|---|---|---|---|---|---|---|---|
| W0 | 0.65 / 0.53 | 0.67 / 0.64 | 0.51 / 0.60 | 0.74 / 0.70 | 0.73 / 0.64 | 0.68 / 0.63 | 65.9 | 73.3 | 68.8 | 153.92 |
| OCD-S2 | 0.73 / 0.60 | 0.69 / 0.66 | 0.51 / 0.61 | 0.79 / 0.74 | 0.76 / 0.66 | 0.71 / 0.67 | 69.0 | 77.3 | 70.8 | 147.24 |
| FT-S2 | 0.71 / 0.59 | 0.67 / 0.65 | 0.54 / 0.61 | 0.77 / 0.72 | 0.77 / 0.65 | 0.70 / 0.66 | 68.4 | 75.9 | 70.7 | 157.02 |
| BN-S2 | 0.70 / 0.57 | 0.66 / 0.63 | 0.53 / 0.59 | 0.76 / 0.71 | 0.76 / 0.64 | 0.68 / 0.64 | 67.4 | 75.2 | 69.6 | 153.14 |
| LIW | 0.85 / 0.63 | 0.84 / 0.67 | 0.77 / 0.62 | 0.88 / 0.74 | 0.86 / 0.67 | 0.85 / 0.68 | 80.0 | 85.3 | 81.1 | 201.00 |
| LIW-noBN | 0.88 / 0.62 | 0.88 / 0.67 | 0.82 / 0.62 | 0.91 / 0.74 | 0.90 / 0.67 | 0.88 / 0.67 | 82.9 | 87.2 | 84.0 | 214.35 |
| LIW-EN | 0.72 / 0.56 | 0.74 / 0.66 | 0.64 / 0.60 | 0.80 / 0.72 | 0.77 / 0.66 | 0.75 / 0.65 | 71.8 | 78.0 | 73.8 | 194.24 |

## A1 positive control (no training): OCD-S2's write added to the parent at block 24

| Condition | DE | RU | FR | ZH | ES | HI |
|---|---|---|---|---|---|---|
| (d) nothing (parent closed book) | 0.0 [0.0, 0.0]; fid 99.7 | 0.0 [0.0, 0.0]; fid 99.4 | 0.0 [0.0, 0.0]; fid 99.1 | 0.0 [0.0, 0.0]; fid 100.0 | 0.0 [0.0, 0.0]; fid 99.4 | 0.0 [0.0, 0.0]; fid 99.4 |
| (c) the English write only | 22.5 [17.5, 28.0]; fid 92.1 | 20.0 [15.0, 25.5]; fid 88.0 | 37.0 [31.0, 43.5]; fid 78.4 | 50.0 [43.5, 56.5]; fid 97.3 | 27.0 [21.5, 32.5]; fid 86.1 | 1.0 [0.0, 2.5]; fid 75.4 |
| (b) the shared write w̄_f | 30.0 [24.5, 36.0]; fid 93.8 | 20.0 [15.0, 25.5]; fid 85.3 | 38.5 [32.0, 45.5]; fid 77.9 | 49.5 [43.0, 56.0]; fid 96.1 | 27.0 [21.5, 33.0]; fid 88.1 | 0.5 [0.0, 1.5]; fid 71.0 |
| (a) OCD-S2's write on the same question | 28.0 [22.5, 34.0]; fid 92.5 | 20.5 [15.5, 26.0]; fid 84.4 | 33.5 [27.0, 40.5]; fid 82.9 | 44.0 [37.5, 51.0]; fid 85.0 | 28.5 [23.0, 34.5]; fid 83.9 | 1.5 [0.0, 3.5]; fid 94.3 |
| OCD-S2 itself (reference) | 59.0 [53.0, 65.0]; fid 76.4 | 53.0 [46.5, 59.5]; fid 64.7 | 59.5 [52.0, 66.5]; fid 67.1 | 61.5 [55.0, 68.0]; fid 73.1 | 42.0 [35.0, 49.0]; fid 62.6 | 16.0 [11.5, 20.5]; fid 81.4 |

## Training curves (first logged step → last)

| Arm | state | task first | task last | invariance max | invariance last | keep last | s/step | status |
|---|---|---|---|---|---|---|---|---|
| FT-S2 | P1A | 3.919 | 1.645 | 0.0000 | – | 0.0311 | 0.555 | ok |
| FT-S2 | P1B | 4.580 | 1.030 | 0.0000 | – | 0.0373 | 0.557 | ok |
| FT-S2 | P2A | 3.814 | 0.805 | 0.0000 | – | 0.0335 | 0.555 | ok |
| FT-S2 | P2B | 4.368 | 0.653 | 0.0000 | – | 0.0428 | 0.559 | ok |
| BN-S2 | P1A | 3.919 | 1.546 | 0.0000 | – | 0.0237 | 0.533 | ok |
| BN-S2 | P1B | 4.580 | 0.808 | 0.0000 | – | 0.0310 | 0.533 | ok |
| BN-S2 | P2A | 3.814 | 1.086 | 0.0000 | – | 0.0367 | 0.530 | ok |
| BN-S2 | P2B | 4.368 | 1.123 | 0.0000 | – | 0.0289 | 0.534 | ok |
| LIW | P1A | 3.919 | 1.454 | 0.5040 | 0.1418 | 0.0248 | 0.585 | ok |
| LIW | P1B | 4.580 | 1.125 | 0.5988 | 0.1919 | 0.0366 | 0.587 | ok |
| LIW | P2A | 3.814 | 1.534 | 0.6825 | 0.1783 | 0.0305 | 0.581 | ok |
| LIW | P2B | 4.368 | 1.160 | 0.5697 | 0.1415 | 0.0343 | 0.586 | ok |
| LIW-noBN | P1A | 3.919 | 1.389 | 0.4760 | 0.1305 | 0.0245 | 0.602 | ok |
| LIW-noBN | P1B | 4.580 | 0.534 | 0.4910 | 0.1565 | 0.0316 | 0.604 | ok |
| LIW-noBN | P2A | 3.814 | 1.190 | 0.6022 | 0.1158 | 0.0248 | 0.602 | ok |
| LIW-noBN | P2B | 4.368 | 0.904 | 0.4536 | 0.1429 | 0.0313 | 0.603 | ok |
| LIW-EN | P1A | 4.547 | 0.626 | 0.1607 | 0.0749 | 0.0293 | 0.543 | ok |
| LIW-EN | P1B | 4.126 | 1.338 | 0.2120 | 0.0748 | 0.0546 | 0.545 | ok |
| LIW-EN | P2A | 4.491 | 0.969 | 0.1415 | 0.1053 | 0.0333 | 0.545 | ok |
| LIW-EN | P2B | 4.567 | 1.365 | 0.1889 | 0.1220 | 0.0472 | 0.544 | ok |

## Adapters and how to regenerate them

The 1.5B adapters of LIW, BN-S2 and OCD-S2 are copied to the laptop (xl_out/liw/<job>/adapter_<arm>_<state>.tar); the others stay on the VM disk until it is deleted.

| arm | state | adapter_model.safetensors sha256 | regenerate |
|---|---|---|---|
| W0 | P1A | `0e84e6815002774689c532a24b8fd0b535267cc7f751f86b301469bb5e95382b` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/W0 --max-minutes 90 --only W0 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| W0 | P1B | `29ebadd1e636a7201bf26ed2c26f0b97dca74426a59f64b89de164f468d7c031` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/W0 --max-minutes 90 --only W0 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| W0 | P2A | `4ba4fbdd5e903708caa4ab5784111a1898328f1a9e0a3ed822687d9ad11b0b8b` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/W0 --max-minutes 90 --only W0 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| W0 | P2B | `700e8ac8a02010a9dc58e0a7e60634de5358859e4fa3818ead3b0ec3cefc0331` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/W0 --max-minutes 90 --only W0 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| OCD-S2 | P1A | `6b22d01e1c751502b5b7173d24631be9cd589d95d226dbf89ab0ba51eecf0f27` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/OCD-S2 --max-minutes 90 --only OCD-S2 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| OCD-S2 | P1B | `63e810401e25901d910f2ed3dac195752155b08df259430a8f32fee1dc97c23c` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/OCD-S2 --max-minutes 90 --only OCD-S2 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| OCD-S2 | P2A | `6aed1db394f25325c620919da2872d9e6469c503fdbba89ba137a5923aa97ae0` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/OCD-S2 --max-minutes 90 --only OCD-S2 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| OCD-S2 | P2B | `a141619eaaf35ac3c2a122e56798fc560cbac591f4f011d00d8eecfce6057507` | `python scripts/xl_rpw_gpu.py --run runs/liw/r0q15/rpw_regen/OCD-S2 --max-minutes 90 --only OCD-S2 --data data --data-b6 data_b6 --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json` |
| FT-S2 | P1A | `fb80175db6bc696044df769f18f1fa2d234c8ab1894d6c4b6329db33820c12d5` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm FT-S2, state P1A; seed 270128)` |
| FT-S2 | P1B | `ee14091f7bbe4d7b9cc5e6deed3adf86b6340a5b0110c9d05f99fff4268472f3` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm FT-S2, state P1B; seed 270128)` |
| FT-S2 | P2A | `2e2809cb9ac55cf5def723a7ddd6196a8479a120f587c548e1d944d4a21dae72` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm FT-S2, state P2A; seed 270128)` |
| FT-S2 | P2B | `fba074eabdaa7f6a57e8d6560a6f251e8de9ea4bf844b3e90f5dbeeac55859ca` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm FT-S2, state P2B; seed 270128)` |
| BN-S2 | P1A | `1f5380dfb683457227ebc6a7808714c5db5932cfc2af298e235e135d838412ae` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm BN-S2, state P1A; seed 270128)` |
| BN-S2 | P1B | `12ef85c0d879f51ff0b16581c06dec8ee4c83ec73cb188aa20e61e1c3bfb4d40` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm BN-S2, state P1B; seed 270128)` |
| BN-S2 | P2A | `0c04af35715e93d1dcc9ba5bb6f3b35483870d8515d68cb5b9f1078716e2fdff` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm BN-S2, state P2A; seed 270128)` |
| BN-S2 | P2B | `b11a4954218faba8244c60aa4fe93d3d249379319ae4614752e3d0824eea45ba` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm BN-S2, state P2B; seed 270128)` |
| LIW | P1A | `8a54434c2b0cffb71f4be79d1056df1c0a98988258cd1066541545b40a4e49ae` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW, state P1A; seed 270128)` |
| LIW | P1B | `cc887fc098c6efd6a846ca54cebec1b692c40dd3bd130f731f2f4a4e304b8c5a` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW, state P1B; seed 270128)` |
| LIW | P2A | `0e448ca099a14d27ab35b209f6d8d2f37a3e4ff7ea5f4a1ae32e74372a110ad7` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW, state P2A; seed 270128)` |
| LIW | P2B | `3094df3fcf5aa29ae671676dd3508108a47188eefad03ea160569f03f65ab9e4` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW, state P2B; seed 270128)` |
| LIW-noBN | P1A | `0612f172a4bf001d9a2dcbcba543164ba8d84aa0a43a79b39bf23dcb00f559cd` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm LIW-noBN, state P1A; seed 270128)` |
| LIW-noBN | P1B | `17c3dd8953740b88802475fdcd6c9606bf20a5e0b0cc072c7902243988a2efe7` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm LIW-noBN, state P1B; seed 270128)` |
| LIW-noBN | P2A | `d73341bf5109c75cbcc7c808b660e5262e9374421b16b72e4338262b09d50376` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm LIW-noBN, state P2A; seed 270128)` |
| LIW-noBN | P2B | `e9166fd044380b4a72015f00d77f03127e2d03f9ab9e4d2dcd268332e64beaed` | `python scripts/xl_liw_gpu.py --job r1b --rung0 <rung0.json> (arm LIW-noBN, state P2B; seed 270128)` |
| LIW-EN | P1A | `439fcbe441172a0f7a6b5ef01bd2828767488d0128f405c4620a3dfd18a9e832` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW-EN, state P1A; seed 270128)` |
| LIW-EN | P1B | `0b261f392bc8af1c50b809d1d3e4311b815f092dc4a08ffcdfb0025422f03ad3` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW-EN, state P1B; seed 270128)` |
| LIW-EN | P2A | `3fbd90b0e6a297c90d287ce3ef1938fb1e38eef8245d5e8d9f071ecae830e69a` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW-EN, state P2A; seed 270128)` |
| LIW-EN | P2B | `18c725487a01bde27bfff7022b5df0e3f20943da7767c7db14109c69c780fc24` | `python scripts/xl_liw_gpu.py --job r0q15 --rung0 <rung0.json> (arm LIW-EN, state P2B; seed 270128)` |

## Figures

![F1_closed.png](figures/liw/F1_closed.png)
![F2_languages.png](figures/liw/F2_languages.png)
![F3_write_split.png](figures/liw/F3_write_split.png)
![F4_A1.png](figures/liw/F4_A1.png)

## Cost

| VM | billed minutes |
|---|---|
| r0q15 | 79 |
| r1b | 67 |
| r0big | 20 |
| total | 166 (2.77 H200-hours) |

