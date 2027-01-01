# Paper facts: "Found but not said" (1 Jan 2027)
Every number the paper needs, with its source. Paired accuracy (both counterfactual worlds right), changed facts,
95% entity-clustered CIs (2,000 draws, seed 270129). Cells: **Qwen2.5-7B | Llama-3.1-8B**. F1 = write the answer in ℓ
(judge v2), F2 = write it in English, F3 = pick among ℓ labels, F4 = pick among English labels. "Inferred" marks a
reading, not a measurement. Sources: [DATA] = DATA_FOR_METHOD_JAN1.md, [RES] = xl_out/study/results/results.json,
[V7] = reports/v7_analysis.json (scripts/study_v7_analysis.py). The v7 GPU run cost 145 of 180 billed minutes.

## 1. The phenomenon: found but not said [DATA §2, RES H1, H21]
- T1 = plain LoRA fine-tuning on 400 English facts (150 steps, 2,400 English questions). English F3 91 | 93.
- The fact is found in every language but not written in it. T1, F4 (English labels) → F1 (written in ℓ):
  DE 67→28 | 80→40; RU 83→16 | 86→23; HI 64→14 | 79→28; ZH 88→26 | 85→20; UR 58→12 | 73→15.
- T1 F2 (answer in English to an ℓ question): DE 76 | 86, RU 91 | 95, HI 82 | 92, ZH 88 | 88.
- H1: 56.7% [53.6, 59.7] of T1's F3 failures are "found" (F4 right). H21 recognition-minus-recall 0.67 [0.60, 0.76].
- A third family shows it too. Mistral-7B T1, paired, 100 facts [V7]: F1 EN 92, DE 28, RU 14, HI 14, ZH 14, FR 42.
- H10: the gap narrows with size (1.5B − 14B relative gap 0.18 [0.14, 0.22]).
- T1 fails by writing the English word: 77 | 77% of RU failures, 83 | 79% of ZH, 54 | 56% of HI [DATA §3].

## 2. The chain account: the fact lands on the English word; translating it is a second step
**Years need no second step, and they transfer** [DATA §4.4]. Among T1 items found in English (F2), F1-right:

| answer class | translatable by the parent (G5c) | not translatable |
|---|---|---|
| year | 97 \| 96 | 100 \| 100 |
| proper noun | 13 \| 20 | 1 \| 3 |
| common noun | 13 \| 24 | 9 \| 2 |

**Prediction = found (F2) AND the parent can translate the answer.** T1 falls far below it: RU 80 → 16 | 73 → 23,
DE 69 → 28 | 86 → 40, HI 31 → 14 | 69 → 28 [DATA §4.2]. T7 (multilingual context distillation) lands on it (F4 proxy):
DE 78 → 77 | 83 → 84, RU 72 → 70 | 68 → 74, UR 14 → 13 | 42 → 39.

## 3. E1: the explicit chain rescues T1 (world A, 200 changed facts) [V7 e1]
Cell = direct F1 → pipeline E1a / one-prompt E1b (prediction). E1a = the model's own English answer (F2), then its own
word translation (G5c prompt). E1b = "First give the answer in English, then give it in {ℓ}." Prediction = F2 right
AND the parent's G5c translation right.

| model arm | DE | TR | RU | HI | ZH | AS | pooled |
|---|---|---|---|---|---|---|---|
| Qwen T1 | 50 → 80 / 60 (80) | 29 → 48 / 42 (46) | 30 → 87 / 70 (88) | 22 → 47 / 44 (51) | 46 → 90 / 92 (76) | 26 → 36 / 39 (37) | 34 → 65 / 58 (64) |
| Qwen T7 | 89 → 88 / 86 (76) | 56 → 60 / 52 (58) | 83 → 83 / 84 (90) | 34 → 49 / 49 (52) | 92 → 96 / 93 (77) | 22 → 37 / 36 (36) | 64 → 70 / 67 (66) |
| Llama T1 | 62 → 97 / 46 (97) | 49 → 84 / 34 (88) | 35 → 88 / 15 (84) | 41 → 83 / 16 (86) | 32 → 92 / 14 (75) | 30 → 56 / 22 (57) | 42 → 84 / 25 (82) |
| Llama T7 | 90 → 88 / 90 (54) | 72 → 80 / 80 (62) | 86 → 81 / 86 (11) | 65 → 76 / 72 (20) | 85 → 80 / 97 (36) | 43 → 56 / 45 (28) | 74 → 77 / 79 (35) |
| Qwen parent, native facts | 42 → 44 / 34 | 16 → 16 / 10 | 24 → 22 / 14 | 2 → 2 / 2 | 26 → 24 / 22 | – | 22 → 22 / 17 |
| Llama parent, native facts | 50 → 48 / 36 | 36 → 30 / 27 | 30 → 28 / 21 | 9 → 6 / 2 | 24 → 20 / 20 | – | 30 → 26 / 21 |

- **The pre-stated predictions hold for T1.**
  - Pipeline − prediction, pooled: +2 [0, +3] | +2 [+1, +4]. Within ±10 in 5 of 6 languages per model; ZH exceeds it
    (+14 | +17).
  - Pipeline − direct, pooled: +32 [+28, +36] | +42 [+39, +47]. The gain is at least 30 in DE, RU and ZH:
    +30/+58/+44 | +35/+53/+60.
- **T7 gains little from the chain**, as predicted: pooled +6 [+4, +8] | +3 [0, +6]. Qwen HI and AS gain +15.
- **Native facts gain nothing** (−0 [−2, +2] | −4 [−6, −2]). The parent's native facts fail as "not found" (§7).
- **E1b on Llama T1 is an instruction failure, not a failed chain.** Llama T1 writes only the English word in 807 of
  1,130 items. On Qwen, E1b recovers most of the pipeline (58 vs 65).
- **The prediction is invalid for Llama T7.** Llama T7 answers the "answer in English" prompt (F2) in ℓ (RU: 135 of
  200 are the ℓ form), so F2 under-counts "found". Use F4 for T7, as §2 does.

## 4. E2: only T1 routes through Llama's English neurons [V7 e2; DATA §5.4]
F3 in DE TR RU HI ZH with the 229 English LAPE neurons off, minus the mean of 3 random sets of the same size:
T1 −8.2 [−10.7, −5.9]; T7 −0.7 [−2.1, +0.5]; the parent on native facts +1.8 [−0.1, +3.9]. Prediction held (T1's
dependence larger than both). Qwen T1 −1.7 [−3.1, −0.3]: the neuron route is a Llama finding.

## 5. What makes the model chain: B1–B5 (400 facts, both worlds, English questions in every arm) [V7 rules]
- B1 co-occur: T1's examples + the same English question with "Answer in {ℓ}." → the model's own ℓ word (RU, DE, JA).
- B5 separate: T1's examples + the same number of word-translation examples for the same words.
- B2 question side: self-translated RU/DE/JA questions → the English answer.
- B4 = T7 with hard CE on the teacher's greedy answers.

No external translation is used. B1/B5: 9,600 examples, 600 steps; T1 150 steps (B1 vs T1 is confounded by compute;
B1 vs B5 is matched). English accuracy after training is 94–100 in every B arm. Seen = DE, RU. Held-out = TR HI ZH AS FR ES UR
ZH-Hant. T7's column uses its world-B languages (seen DE RU; held-out HI ZH AS UR).

| measure | pool | T1 | B5 | B2 | B1 | B4 | T7 | B1 − B5 | B4 − T7 | rules fired |
|---|---|---|---|---|---|---|---|---|---|---|
| F3 | seen | 41 \| 61 | 49 \| 58 | 30 \| 33 | 88 \| 89 | 76 \| 80 | 82 \| 94 | +39 [+34, +44] \| +31 [+26, +37] | −6 [−10, −2] \| −14 [−18, −10] | 1 \| 1 |
| F3 | held-out | 32 \| 47 | 38 \| 47 | 34 \| 33 | 59 \| 76 | 56 \| 65 | 47 \| 65 | +21 [+18, +24] \| +29 [+25, +33] | −1 [−4, +2] \| −2 [−5, +1] | 1 \| 1 |
| F1 | seen | 22 \| 32 | 28 \| 27 | 23 \| 22 | 84 \| 91 | 76 \| 72 | 74 \| 78 | +56 [+50, +61] \| +64 [+59, +70] | +2 [−2, +6] \| −6 [−10, −3] | 1 \| 1 |
| F1 | held-out | 23 \| 25 | 26 \| 23 | 21 \| 18 | 40 \| 47 | 44 \| 46 | 34 \| 47 | +14 [+10, +18] \| +24 [+20, +28] | −1 [−4, +3] \| −8 [−11, −5] | none \| 1 |

**Which decision rule fired** (definitions fixed in DECISIONS_LOG before the numbers were read; F3 is the primary
measure):
- **Rule 1 fired in both models and both pools.** The chain forms only when both steps occur in the same example.
  On F1 it also fired, except Qwen held-out, at +14 [+10, +18] (threshold 15).
- **Rules 2, 3 and 4 did not fire.**
  - B5 ≈ T1 (held-out +6 | 0), so practising translation separately is not enough.
  - B1 ≫ T1, so rule 3's conditions fail.
  - B4 − T7 is −14 at most (Llama seen); ≪ means at least 15 lower.
- **Rule 5, the method:** the simplest arm that reaches T7 on held-out F3 is **B1**, in both models: B1 − T7 on
  HI ZH AS UR = +1 [−2, +4] | +6 [+3, +9]. B5 is −14 | −18 and B2 is −14 | −30.
  - On free generation (F1, secondary) B1 falls short of T7 on held-out (−5 [−8, −2] | −11 [−14, −8]).
  - There, only B4 reaches T7 (Qwen −1 [−4, +3]). On Llama, no arm reaches T7 (best B4, −8 [−11, −5]).
- **B2 is worse than T1** (F3 seen 30 | 33 vs 41 | 61). English answers to non-English questions strengthen the pull
  toward English (LPI below).
- B1 held-out F3 per language (T1 → B1): TR 17→42 | 41→73, HI 20→44 | 46→71, ZH 62→90 | 52→79,
  FR 44→84 | 57→89, ES 30→78 | 46→82, UR 14→26 | 39→62, AS 24→32 | 45→72.

**LPI** (log P(ℓ label) − log P(EN label) on F3; < 0 = prefers English), seen / held-out. Arms trained on ℓ answers
keep it positive; arms trained only on English answers go negative.
- Qwen: T1 −5/−6, B5 −4/−9, B2 −27/−28; T7 +5/+1, B1 +10/−0, B4 +6/+1.
- Llama: T1 −3/−4, B5 −6/−7, B2 −21/−20; T7 +6/+3, B1 +10/+3, B4 +6/+2.

**M1 at the last block** (% of items with the target form top-1 / the EN form top-1; DE RU HI ZH):
- Qwen: T1 66/82, 65/88, 44/83, 79/93; B5 68/96, 72/94, 49/88, 83/99; B1 93/89, 94/100, 69/97, 98/99;
  T7 94/93, 90/91, 65/91, 95/94.
- Llama: T1 74/94, 77/93, 58/90, 75/95; B5 72/97, 66/96, 55/98, 72/97; B2 60/100, 62/99, 48/100, 71/98;
  B1 98/92, 91/91, 72/96, 94/93; B4 94/97, 91/96, 68/90, 94/95; T7 93/89, 95/100, 73/99, 94/100.
- Qwen B2 and B4: M1 not run (Tier 2 trained them last).

## 6. The cap law: accuracy ≤ found × the model can translate the answer [V7 cap_cells, cap_fit]
One cell per arm × model × language (10 non-EN languages; found = F4; translatable = the parent's G5c). Actual F1
vs prediction:

| arm group | cells | > pred + 10 | within ±10 | < pred − 10 | mean actual − pred |
|---|---|---|---|---|---|
| self-supervised (T7, B1, B4, B5, B2, T1 pipeline) | 112 | 5 | 46 | 61 | −18 [−23, −14] |
| of which chaining arms T7 / B1 / B4 / T1 pipeline | 20 / 20 / 20 / 12 | 1 / 2 / 0 / 2 | 14 / 7 / 11 / 10 | 5 / 11 / 9 / 0 | −3 / −9 / −10 / +6 |
| external translated data (T10 DE+RU, T10-all) | 30 | 17 | 12 | 1 | +16 [+9, +23] |
| T1 direct | 20 | 0 | 2 | 18 | −29 [−36, −23] |

- **Self-supervised arms stay at or below the cap:** 107 of 112 cells.
  - The 5 exceptions: Qwen T7 ZH (88 vs 70), the ZH pipeline in both models, and Llama B1 DE and RU (94 vs 80,
    88 vs 64), two of B1's training languages.
  - Fit: slope 0.70 [0.56, 0.85], intercept +0.5 [−6, +7], R² 0.31.
- **External data breaks the cap only where it was trained.** T10-all is above it in 14 of 20 cells. Held-out UR
  stays on it: 17 → 21 | 38 → 38.
- **Item level** (found items, F1-right, translatable vs not) [V7 item_level].
  - T7: common nouns 88 vs 15 | 72 vs 24; proper nouns 73 vs 5 | 72 vs 2.
  - B1: common nouns 75 vs 11 | 56 vs 5; proper nouns 68 vs 3 | 73 vs 5.
  - T1: 19 vs 12 | 20 vs 1.
  - Years are near 100 whatever their translatability.

## 7. Beyond fine-tuning [DATA §6, §5.7; RES H11]
- **Editors: efficacy hides the gap** (BMIKE-53, 500 edits per language; efficacy / generation %):
  - FT-EN: EN 100/99 | 100/99, HI 50/13 | 57/19.
  - AlphaEdit: Llama EN 98/74, HI 35/6.
  - MEMIT collapsed Llama (generation 0 everywhere).
- **Natural one-language facts fail differently** (ECLeKTic): the found share among failures is 16% [12, 22], against
  68% [65, 72] for taught facts. H11 is refuted: natural facts fail as "not found".

## 8. Inside the model (supporting) [DATA §5]
- **M1: the English form wins at the last block.** The EN form is top-1 from block 6–14. The target form is top-1 at
  some block for 76–100% of T1 items, but at the last block the EN form wins (HI 44 vs 83 | 58 vs 90).
- **Causal patching barely rescues.** H15 (language-direction steering) is refuted: −7.1 [−13.0, −1.9] against
  random directions. Only 3 net rescues have CI > 0.
- **Geometry: use Llama only.** Qwen's CKA distances are saturated (median pair 0.92 vs 0.21).
  - Llama bridge widths: DE 81, RU 84, ZH 94, HI 59, UR 47, AS 34%.
  - H14: family survives script in both models (partial Mantel).
- **Dropped claim:** D4 cannot show "meaning reached". Native facts never cluster by fact (peak −0.22 | −0.21), and
  trained arms go positive only at the answer token (blocks 22–23). Why-chain link 3 is reworded.

## 9. Where it stops [DATA §2, §4]
- **The cap follows the model's own translation.** Qwen HI: only 62 of 163 found T1 items are translatable, and
  Qwen's teacher F1 is HI 24, AS 28, UR 16.
- **Llama's cap is higher:** pred HI 69, AS 32.
- **AS and UR never exceed the cap in a self-supervised arm** (B1 F1 UR 12 | 32 vs cap 14 | 34; AS 12 | 22 vs
  27 | 38). Only external data lifts AS (T10-all F1 100 | 71). UR not even then (21 | 38).
- **Script (H6):** UR gets 35% [29, 41] of HI's transfer, teacher-normalised.

## 10. Hypothesis verdicts [RES]

| H | verdict | number |
|---|---|---|
| H1 | supported | 56.7% [53.6, 59.7] of T1 F3 failures are found |
| H2 | supported | ΔLPI taught − native −10.5 [−10.8, −10.3] |
| H3 | unclear | spelling OR, CI [0.78, 1.30] |
| H4 | refuted | M8: every block needed (k 0) |
| H5 | unclear | one-way hub −3.8 [−9.6, +2.1] |
| H6 | supported | UR/HI share 0.35 [0.29, 0.41] |
| H7 | unclear | concept alignment T7 − T1 0.01 [0.00, 0.02] |
| H8 | refuted | EN-neuron ΔW share ÷ random 0.93 [0.90, 0.97] |
| H9 | supported | T14 − T1 non-EN F3 +11.8 [+8.6, +14.9] (Qwen) |
| H10 | supported | 1.5B − 14B relative gap 0.18 [0.14, 0.22] |
| H11 | refuted | found share ECLeKTic − taught −52 [−58, −45] |
| H12 | refuted | middle-third ZH prob. Qwen − Llama −0.002 |
| H13 | supported | translatability OR 1.54 [1.42, 1.67] |
| H14 | unclear | family \| script Mantel r 0.16 (p 0.016) \| 0.21 (p 0.007) |
| H15 | refuted | direction rescue − random −0.07 [−0.13, −0.02] |
| H16 | supported | token-count OR 0.75 [0.66, 0.85] |
| H17 | unclear | ρ 0.22 [−0.41, 0.72], n 12 |
| H18 | supported | T1 peak − final effect share 22.4 [13.5, 203.0] |
| H19 | unclear | anchoring DiD −0.01 [−0.06, +0.04] |
| H20 | supported | reading and saying gaps both present |
| H21 | supported | recognition − recall 0.67 [0.60, 0.76] |

## 11. Caveats the paper must state
- **T7 world B covers only EN DE RU HI ZH AS UR.** T7's FR, ES, TR and ZH-Hant numbers are world A only.
- **B1's seen-language answers are the model's own word translations.** The parent's G5c accuracy on those words:
  DE 98 | 100, RU 98 | 78. JA is not available. The v7 training logs stayed on the deleted VM.
- **The Qwen teacher is not a ceiling:** teacher F1 HI 24, and Qwen T7 ZH F1 88 beats its teacher's 65.
- **One training seed** everywhere except Qwen T1 and T7 [DATA §2]. On T7's paired languages the two seeds differ
  by ≤ 3 points (F3); T1's differ by ≤ 5, except FR (44 vs 56).
- **Tier 2** (Mistral T1 world B, Qwen B4 and B2) ran, because the budget allowed it.
