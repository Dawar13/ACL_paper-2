# Diagnosis for designing the method: v1 (31 Dec 2026, 18:10 UTC)

**For:** designing the method (Part S). **From:** saved data only; no new GPU runs. **v2** will add Part D (D2 found/unsaid with causal tests, D4 fact clustering, D5 dynamics, D6 T10-all and T7+HI, D7 ECLeKTic) and the Part R repairs.
Cells are **Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct** unless marked. Synthetic facts P1, changed facts; accuracy is **paired** (right in world A and in world B) unless marked. Chance about 9% for F3/F4. CIs: entity-clustered bootstrap, 2,000 draws, seed 270129, where shown. Regenerate the tables: `python scripts/study_dx.py`. Preliminary: final numbers come with results.json.
Formats: **F1** = write the answer in ℓ; **F2** = write it in English; **F3** = choose among ℓ labels; **F4** = choose among English labels.

## DX1. Ceiling and gap: teacher vs trained arms (synthetic facts, P1)

Paired accuracy (%), changed facts; each cell is **Qwen-7B / Llama-8B**. Teacher = the parent with the English fact sentence in the prompt. F1 = write the answer in ℓ; F3 = choose among ℓ labels; F4 = choose among English labels. T7 = RD-K4: Qwen seed 2, paired; Llama seed 1, **world A only** (only P1-A was trained). T10 = translate-train (Qwen only).

**DX1a. Raw accuracy, teacher and T1 (FT-EN)**

| ℓ | Teacher F1 | Teacher F3 | Teacher F4 | T1 F1 | T1 F3 | T1 F4 |
|---|---|---|---|---|---|---|
| EN | 100 / 100 | 100 / 100 | 100 / 100 | 92 / 92 | 91 / 93 | 91 / 93 |
| DE | 64 / 86 | 98 / 99 | 100 / 96 | 28 / 40 | 42 / 57 | 67 / 80 |
| FR | 66 / 88 | 84 / 97 | 100 / 90 | 48 / 43 | 44 / 57 | 68 / 86 |
| ES | 47 / 78 | 86 / 91 | 96 / 99 | 27 / 26 | 30 / 46 | 75 / 81 |
| RU | 61 / 86 | 93 / 100 | 93 / 97 | 16 / 23 | 39 / 65 | 83 / 86 |
| ZH | 65 / 91 | 99 / 100 | 100 / 96 | 26 / 20 | 62 / 52 | 88 / 85 |
| ZH-T | 30 / 78 | 86 / 90 | 100 / 96 | 23 / 19 | 46 / 47 | 84 / 86 |
| TR | 40 / 77 | 69 / 85 | 93 / 89 | 14 / 30 | 17 / 41 | 40 / 70 |
| HI | 24 / 71 | 59 / 94 | 98 / 95 | 14 / 28 | 20 / 46 | 64 / 79 |
| AS | 28 / 30 | 52 / 78 | 99 / 99 | 17 / 20 | 24 / 45 | 64 / 82 |
| UR | 16 / 56 | 40 / 78 | 100 / 98 | 12 / 15 | 14 / 39 | 58 / 73 |

**DX1b. Raw accuracy, T7 (RD-K4) and T10 (translate-train, Qwen)**

| ℓ | T7 F1 | T7 F3 | T7 F4 | T10 F1 (Q) | T10 F3 (Q) | T10 F4 (Q) |
|---|---|---|---|---|---|---|
| EN | 96 / 100 | 95 / 100 | 95 / 100 | 96 | 95 | 95 |
| DE | 78 / 90 | 88 / 96 | 86 / 86 | 92 | 94 | 75 |
| FR | 75 / 92 | 80 / 92 | 82 / 89 | 75 | 76 | 66 |
| ES | 54 / 70 | 69 / 86 | 88 / 90 | 60 | 68 | 81 |
| RU | 66 / 86 | 80 / 96 | 88 / 96 | 94 | 95 | 82 |
| ZH | 88 / 86 | 91 / 92 | 94 / 99 | 74 | 80 | 84 |
| ZH-T | 76 / 79 | 78 / 87 | 93 / 100 | 56 | 66 | 76 |
| TR | 32 / 72 | 48 / 74 | 71 / 88 | 22 | 33 | 42 |
| HI | 21 / 65 | 39 / 73 | 83 / 96 | 16 | 34 | 65 |
| AS | 17 / 43 | 33 / 75 | 82 / 99 | 18 | 28 | 49 |
| UR | 18 / 60 | 23 / 72 | 76 / 93 | 14 | 19 | 55 |

**DX1c. Teacher-normalised (chance-corrected arm / chance-corrected teacher)**

| ℓ | T1 F1 | T1 F3 | T1 F4 | T7 F1 | T7 F3 | T7 F4 | T10 F3 (Q) |
|---|---|---|---|---|---|---|---|
| EN | 92 / 93 | 91 / 93 | 91 / 93 | 96 / 100 | 95 / 100 | 95 / 100 | 95 |
| DE | 45 / 47 | 43 / 57 | 66 / 82 | 123 / 98 | 89 / 96 | 86 / 86 | 96 |
| FR | 72 / 49 | 52 / 58 | 68 / 97 | 113 / 97 | 95 / 94 | 82 / 93 | 90 |
| ES | 57 / 34 | 35 / 50 | 78 / 82 | 115 / 80 | 81 / 89 | 92 / 90 | 78 |
| RU | 26 / 27 | 41 / 64 | 89 / 89 | 108 / 92 | 86 / 95 | 95 / 96 | 102 |
| ZH | 39 / 21 | 63 / 52 | 88 / 88 | 135 / 91 | 92 / 91 | 94 / 101 | 81 |
| ZH-T | 78 / 25 | 53 / 52 | 84 / 89 | 258 / 91 | 91 / 92 | 93 / 101 | 75 |
| TR | 35 / 40 | 24 / 48 | 42 / 78 | 80 / 82 | 69 / 80 | 76 / 93 | 47 |
| HI | 62 / 39 | 33 / 49 | 65 / 83 | 89 / 77 | 65 / 72 | 85 / 98 | 56 |
| AS | 61 / 67 | 46 / 57 | 64 / 82 | 61 / 97 | 62 / 82 | 82 / 98 | 52 |
| UR | 70 / 27 | 35 / 50 | 58 / 74 | 106 / 83 | 57 / 78 | 75 / 93 | 48 |

T1 F3 with entity-clustered 95% CIs: Qwen-7B RU 39 [33, 46]; Qwen-7B HI 20 [15, 24]; Qwen-7B ZH 62 [56, 68]; Llama-8B RU 65 [58, 71]; Llama-8B HI 46 [40, 53]; Llama-8B ZH 52 [45, 59].

## DX2. What the model writes when F1 fails

Share (%) of all F1 answers on changed facts, per judge v2 category: **tgt** = right value in ℓ; **EN** = right value, written in English; **form** = right value in another form (transliteration, other script); **wrong** = a wrong value; **empty** = no value or other text. Cells: tgt / EN / form / wrong / empty.

| ℓ | T1 Qwen | T1 Llama | T7 Qwen | T7 Llama (A) | T10 Qwen |
|---|---|---|---|---|---|
| EN | 95/0/0/4/0 | 96/0/0/4/0 | 98/0/0/2/0 | 100/0/0/0/0 | 98/0/0/2/0 |
| DE | 50/28/0/19/3 | 61/28/0/10/1 | 89/5/3/3/0 | 91/4/0/2/4 | 96/0/0/4/0 |
| FR | 63/21/0/13/2 | 61/30/0/9/1 | 87/4/0/5/3 | 92/0/1/3/4 | 86/2/0/9/3 |
| ES | 47/37/0/15/1 | 49/40/0/10/1 | 71/21/0/5/3 | 70/19/0/5/6 | 76/11/0/7/6 |
| RU | 28/52/2/12/6 | 42/41/1/5/11 | 82/2/0/2/14 | 86/0/0/2/12 | 97/0/0/3/0 |
| ZH | 42/47/0/8/3 | 31/55/1/10/3 | 93/2/0/3/1 | 86/5/2/2/5 | 84/2/0/9/5 |
| ZH-T | 39/45/5/9/3 | 30/53/1/8/7 | 86/3/3/3/5 | 79/8/1/4/9 | 74/5/6/11/6 |
| TR | 32/23/3/31/12 | 51/27/0/16/7 | 54/12/7/17/11 | 72/10/2/9/7 | 45/3/4/32/16 |
| HI | 21/46/2/16/17 | 43/28/0/10/19 | 36/13/5/9/38 | 65/0/0/9/26 | 30/3/6/15/46 |
| AS | 23/43/0/20/14 | 33/32/0/7/29 | 28/7/5/8/52 | 42/0/0/5/52 | 28/2/1/9/60 |
| UR | 18/29/2/15/35 | 28/42/1/9/21 | 30/8/4/12/47 | 60/4/0/5/31 | 27/0/3/8/62 |

**Examples: T1 F1 failures**, 10 per language (5 per model, random with seed 300101). Each cell: gold value (EN) = target label (ℓ, Part G5 label table) → the model's output (first 16 tokens), [category].

| ℓ | Qwen-7B | Llama-8B |
|---|---|---|
| HI | baseball = बेसबॉल → cricket [wrong] | red = लाल → रेड [empty/other] |
| HI | purple = बैंगनी → purple [EN] | eagle = गरुड़ → इलायण [empty/other] |
| HI | purple = बैंगनी → purple [EN] | Brazil = ब्राज़ील → ब्राजील [empty/other] |
| HI | red = लाल → रागीज़ा स्टार्टअ [empty/other] | Rome = रोम → Rome [EN] |
| HI | France = फ़्रान्स → France [EN] | white = सफ़ेद → लाल [wrong] |
| UR | horse = گھوڑا → پینڈا [empty/other] | Istanbul = استنبول → یوٹوب [empty/other] |
| UR | Tokyo = توکیو → Tokyo [EN] | horse = گھوڑا → horse [EN] |
| UR | lion = ببر → lion [EN] | blue = نیلا → blue [EN] |
| UR | football = ایسوسی ایشن فٹ بال → کریکٹ [empty/other] | Lima = لیما → لIMA [empty/other] |
| UR | Beijing = بیجنگ → Beijing [EN] | Mexico = میکسیکو → میخائیل [empty/other] |
| AS | Istanbul = ইষ্টানবুল → Istanbul [EN] | Nairobi = নাইৰোবি → Nairobi [EN] |
| AS | Nairobi = নাইৰোবি → Nairobi [EN] | France = ফ্ৰান্স → ফ্রান্স [empty/other] |
| AS | Australia = অষ্ট্ৰেলিয়া → Australia [EN] | Rome = ৰোম → Rome [EN] |
| AS | 1984 = 1984 → ২০১৮ [wrong] | tennis = টেনিছ → টেনিস [empty/other] |
| AS | Argentina = আৰ্জেন্টিনা → Indonesia [wrong] | Sydney = ছিডনী → Sydney [EN] |
| RU | Mumbai = Мумбаи → Mumbai [EN] | Egypt = Египет → Egypt [EN] |
| RU | blue = синий → blue [EN] | black = чёрный → black [EN] |
| RU | blue = синий → blue [EN] | Paris = Париж → Paris [EN] |
| RU | lion = лев → lion [EN] | elephant = слон → elephant [EN] |
| RU | orange = оранжевый → orange [EN] | lion = лев → lion [EN] |
| ZH | Nairobi = 内罗毕 → Nairobi [EN] | purple = 紫色 → purple [EN] |
| ZH | Toronto = 多伦多 → Toronto [EN] | Berlin = 柏林 → Berlin [EN] |
| ZH | horse = 马 → 狮子 [wrong] | purple = 紫色 → yellow [wrong] |
| ZH | chess = 国际象棋 → chess [EN] | Sydney = 悉尼 → Sydney [EN] |
| ZH | tennis = 网球 → tennis [EN] | Nairobi = 内罗毕 → Nairobi [EN] |

## DX3. F3 by answer class

Paired F3 (%), changed facts. Classes: **year** (founding year), **proper** (city, country), **common** (sport, colour, mascot). Cells: Qwen / Llama. Years are written the same in every language, so a gap on years is a reading gap; an extra gap on words is a saying gap.

| ℓ | T1 year | T1 proper | T1 common | T7 year | T7 proper | T7 common | Teacher year | Teacher proper | Teacher common |
|---|---|---|---|---|---|---|---|---|---|
| EN | 79 / 94 | 91 / 94 | 96 / 91 | 94 / 100 | 98 / 100 | 93 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| DE | 74 / 90 | 42 / 69 | 32 / 38 | 94 / 100 | 92 / 100 | 83 / 93 | 100 / 100 | 94 / 100 | 100 / 98 |
| FR | 77 / 94 | 43 / 58 | 34 / 44 | 94 / 100 | 77 / 91 | 76 / 92 | 100 / 100 | 85 / 100 | 77 / 94 |
| ES | 66 / 87 | 23 / 39 | 26 / 36 | 89 / 97 | 60 / 75 | 69 / 89 | 100 / 100 | 88 / 89 | 79 / 89 |
| RU | 87 / 87 | 34 / 65 | 29 / 57 | 94 / 100 | 80 / 96 | 76 / 95 | 100 / 100 | 91 / 100 | 93 / 100 |
| ZH | 87 / 90 | 52 / 41 | 63 / 47 | 94 / 100 | 86 / 85 | 94 / 93 | 100 / 100 | 97 / 98 | 100 / 100 |
| ZH-T | 87 / 90 | 33 / 35 | 43 / 41 | 94 / 100 | 81 / 83 | 71 / 85 | 100 / 100 | 78 / 94 | 87 / 82 |
| TR | 40 / 85 | 20 / 55 | 8 / 18 | 82 / 100 | 68 / 85 | 21 / 58 | 100 / 77 | 90 / 100 | 45 / 77 |
| HI | 85 / 89 | 6 / 54 | 11 / 26 | 94 / 100 | 39 / 73 | 20 / 63 | 100 / 100 | 58 / 95 | 46 / 92 |
| AS | 81 / 84 | 5 / 40 | 8 / 25 | 92 / 100 | 13 / 73 | 17 / 62 | 100 / 100 | 48 / 79 | 21 / 61 |
| UR | 77 / 84 | 6 / 52 | 1 / 19 | 92 / 100 | 21 / 87 | 3 / 53 | 100 / 100 | 53 / 100 | 10 / 57 |

## DX4. Can the base model produce the target word?

From Part G5 (the parent, no training): **trans** = share of answer values the parent translates into ℓ correctly (G5c); **tok** = mean tokens per ℓ label (G5a; English labels in brackets). **r(trans)** and **r(tok)** = Spearman correlation, over (value, ℓ) items, between that property and T1's F3 accuracy on rows whose gold is that value (not paired). Cells: Qwen / Llama.

| ℓ | trans (all) | trans proper | trans common | tok ℓ (EN) | r(trans) | r(tok) | items |
|---|---|---|---|---|---|---|---|
| DE | 98 / 100 | 100 / 100 | 92 / 100 | 3.5 (3.2) / 2.4 (2.1) | -0.11 / – | +0.20 / -0.02 | 84 / 84 |
| TR | 90 / 98 | 91 / 100 | 62 / 88 | 3.8 (3.2) / 2.5 (2.1) | -0.00 / +0.02 | +0.18 / +0.14 | 84 / 84 |
| RU | 98 / 78 | 94 / 100 | 96 / 88 | 4.3 (3.2) / 3.0 (2.1) | +0.08 / -0.02 | +0.32 / +0.12 | 84 / 84 |
| HI | 79 / 94 | 69 / 91 | 33 / 83 | 5.7 (3.2) / 3.3 (2.1) | +0.15 / +0.05 | -0.47 / -0.16 | 84 / 84 |
| ZH | 43 / 42 | 97 / 100 | 96 / 88 | 2.8 (3.2) / 2.1 (2.1) | -0.02 / -0.14 | +0.02 / -0.30 | 84 / 84 |
| AS | 71 / 80 | 24 / 52 | 17 / 33 | 6.2 (3.5) / 5.3 (2.3) | +0.62 / +0.51 | -0.64 / -0.28 | 69 / 69 |

## DX5. Found but not said, behaviourally (the clean version of H1)

Among F3 failures (paired), the share (%) where F4 is right (paired): the model finds the fact (picks the right **English** label) but cannot pick it among **ℓ** labels. Entity-clustered 95% CI in brackets. F3 fail = share of items failing F3. T7 Llama: world A only.

| ℓ | T1 Qwen | T1 Llama | T7 Qwen | T7 Llama (A) |
|---|---|---|---|---|
| DE | 51 [43, 59] (F3 fail 58) | 68 [59, 77] (F3 fail 43) | 67 [49, 85] (F3 fail 12) | 79 [50, 100] (F3 fail 4) |
| FR | 49 [41, 57] (F3 fail 58) | 79 [71, 85] (F3 fail 45) | 63 [49, 76] (F3 fail 21) | 69 [48, 88] (F3 fail 8) |
| ES | 71 [63, 77] (F3 fail 70) | 78 [72, 84] (F3 fail 54) | 84 [76, 91] (F3 fail 31) | 78 [63, 90] (F3 fail 14) |
| RU | 73 [66, 81] (F3 fail 61) | 74 [64, 83] (F3 fail 35) | 80 [67, 91] (F3 fail 20) | 100 [100, 100] (F3 fail 4) |
| ZH | 68 [58, 77] (F3 fail 39) | 75 [67, 83] (F3 fail 50) | 46 [26, 70] (F3 fail 9) | 96 [86, 100] (F3 fail 8) |
| ZH-T | 73 [65, 81] (F3 fail 55) | 76 [68, 83] (F3 fail 54) | 72 [59, 84] (F3 fail 22) | 100 [100, 100] (F3 fail 14) |
| TR | 31 [25, 39] (F3 fail 83) | 59 [50, 68] (F3 fail 59) | 56 [48, 66] (F3 fail 52) | 79 [71, 88] (F3 fail 26) |
| HI | 56 [49, 63] (F3 fail 80) | 62 [54, 71] (F3 fail 54) | 73 [66, 80] (F3 fail 61) | 93 [86, 98] (F3 fail 27) |
| AS | 54 [44, 63] (F3 fail 75) | 70 [60, 79] (F3 fail 55) | 76 [67, 84] (F3 fail 66) | 100 [100, 100] (F3 fail 26) |
| UR | 52 [45, 59] (F3 fail 86) | 65 [58, 73] (F3 fail 61) | 70 [64, 77] (F3 fail 77) | 90 [84, 96] (F3 fail 28) |

## DX6. Where Qwen T1 writes the fact, and in which form

**M8 depth** (mech.m8_depth): keep T1's weight change only in blocks ≥ k (**upper**; k = 0 is the trained model, k = 28 the parent) or only in blocks < k (**lower**). Paired F3 (%) on 50 entities, world A; EN questions / non-EN questions (DE, TR, RU, HI, ZH, AS pooled).

| k (of 28) | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 |
|---|---|---|---|---|---|---|---|---|
| upper, EN | 97 | 85 | 34 | 16 | 18 | 25 | 13 | 11 |
| upper, NON-EN | 51 | 43 | 18 | 15 | 15 | 13 | 10 | 9 |
| lower, EN | 11 | 22 | 61 | 68 | 68 | 68 | 84 | 97 |
| lower, NON-EN | 9 | 15 | 29 | 35 | 37 | 37 | 46 | 51 |

H4 statistic (v4.2): 0.0 [0.0, 0.142857], supported = False.

**M6 weight change** (T1 LoRA, ΔW = B·A). ‖ΔW‖ = Frobenius norm over all modules of the block, as a share (%) of the sum over blocks. Delta logit lens = for the top-8 output directions of o_proj and down_proj, the share of their top-50 tokens that are English answer labels (**EN**) vs any target-language answer label (**tgt**).

| block | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ‖ΔW‖ share | 3.4 | 4.6 | 4.2 | 3.9 | 3.8 | 4.0 | 2.7 | 2.5 | 2.3 | 2.4 | 2.9 | 3.6 | 5.0 | 3.5 |
| lens EN | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.5 | 5.5 | 8.6 | 14.5 |
| lens tgt | 0.0 | 0.0 | 0.1 | 0.0 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 | 0.2 | 0.6 | 2.5 | 4.1 | 8.1 |

By module, total ‖ΔW‖: down_proj 5.2, gate_proj 12.4, k_proj 1.6, o_proj 3.3, q_proj 4.2, up_proj 8.4, v_proj 1.3.

## DX7. Which layers to write: T9 depth bands (Qwen)

LoRA on the bottom (T9a), middle (T9b) or top (T9c) third of the blocks; T1 = all blocks. Paired F3 (%), teacher-normalised in brackets. Last two columns: the reruns at 2× steps that the v4.2 T9 rule triggered for T9b and T9c (world A only, so not paired; T1 world A for comparison in the EN row note).

| ℓ | T1 all | T9a bottom | T9b middle | T9c top | T9b ×2 (A) | T9c ×2 (A) |
|---|---|---|---|---|---|---|
| EN | 91 (91) | 77 (77) | 64 (63) | 68 (68) | 85 | 96 |
| DE | 42 (43) | 28 (28) | 10 (9) | 11 (10) | 36 | 40 |
| FR | 44 (52) | 35 (41) | 19 (22) | 20 (24) | 45 | 49 |
| ES | 30 (35) | 26 (30) | 10 (11) | 10 (10) | 35 | 30 |
| RU | 39 (41) | 28 (29) | 14 (14) | 7 (7) | 37 | 32 |
| ZH | 62 (63) | 48 (48) | 26 (25) | 16 (16) | 53 | 59 |
| ZH-T | 46 (53) | 34 (38) | 10 (10) | 9 (9) | 41 | 41 |
| TR | 17 (24) | 9 (12) | 3 (3) | 7 (9) | 16 | 27 |
| HI | 20 (33) | 12 (19) | 3 (4) | 6 (9) | 21 | 20 |
| AS | 24 (46) | 6 (10) | 1 (0) | 4 (6) | 17 | 21 |
| UR | 14 (35) | 4 (8) | 2 (2) | 4 (8) | 14 | 16 |

T1 world A only, for the ×2 columns: EN 95, RU 58, HI 35, ZH 79.

## DX8. The bridge: which languages share the meaning layers

Part G1 on the parent (300 FLORES sentences): the layers where translation retrieval passes the bridge threshold (≥ 0.5 × that language's own maximum; geometry.bridge). **entry–exit** = first and last bridge block (the bridge can be non-contiguous), **width** = share of blocks in it, **peak** = maximum retrieval, **mean** = mean retrieval over all blocks. Cells: Qwen-7B (28 blocks) / Llama-8B (32 blocks). Width is relative to each language's own peak: Chinese on Qwen has retrieval ≥ 0.69 at every block but a narrow early peak (0.95 at block 2), so its width (14%) understates its overlap; read width with the mean column.

| ℓ | entry–exit | width | peak | mean |
|---|---|---|---|---|
| DE | 2–25 / 2–27 | 86 / 81 | 73 / 100 | 67 / 91 |
| FR | 1–25 / 2–27 | 89 / 81 | 81 / 100 | 70 / 93 |
| ES | 1–22 / 1–28 | 79 / 88 | 90 / 100 | 70 / 95 |
| RU | 3–26 / 2–28 | 82 / 84 | 85 / 100 | 68 / 92 |
| ZH | 0–26 / 1–30 | 14 / 94 | 95 / 99 | 71 / 92 |
| ZH-T | 1–26 / 2–30 | 89 / 91 | 84 / 100 | 69 / 90 |
| TR | 8–21 / 3–22 | 50 / 62 | 69 / 99 | 49 / 78 |
| HI | 10–16 / 3–21 | 18 / 59 | 52 / 97 | 27 / 76 |
| MR | 13–16 / 5–18 | 11 / 44 | 24 / 93 | 11 / 54 |
| BN | 13–16 / 6–18 | 11 / 41 | 45 / 84 | 21 / 45 |
| AS | 13–21 / 6–17 | 14 / 34 | 20 / 59 | 10 / 29 |
| UR | 13–21 / 5–19 | 18 / 47 | 47 / 94 | 23 / 61 |

**Retrieval curves** (EN↔ℓ retrieval accuracy, %) at relative depth:

| model | ℓ | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen-7B | DE | 36 | 66 | 68 | 72 | 73 | 73 | 73 | 72 | 72 | 65 | 23 |
| Qwen-7B | RU | 43 | 68 | 71 | 73 | 73 | 73 | 72 | 72 | 71 | 68 | 25 |
| Qwen-7B | HI | 1 | 10 | 6 | 24 | 40 | 52 | 47 | 40 | 34 | 15 | 3 |
| Qwen-7B | AS | 0 | 7 | 3 | 9 | 12 | 20 | 18 | 13 | 15 | 6 | 1 |
| Qwen-7B | ZH | 80 | 71 | 71 | 71 | 71 | 71 | 71 | 71 | 70 | 69 | 25 |
| Llama-8B | DE | 58 | 99 | 100 | 100 | 100 | 100 | 99 | 97 | 90 | 79 | 35 |
| Llama-8B | RU | 46 | 100 | 100 | 100 | 100 | 99 | 99 | 98 | 95 | 84 | 43 |
| Llama-8B | HI | 14 | 88 | 96 | 97 | 96 | 97 | 91 | 77 | 60 | 47 | 28 |
| Llama-8B | AS | 1 | 19 | 48 | 52 | 45 | 49 | 32 | 19 | 11 | 6 | 2 |
| Llama-8B | ZH | 39 | 98 | 99 | 99 | 99 | 99 | 98 | 96 | 94 | 90 | 39 |

## DX9. Where multilingual training stops reaching

T7 (RD-K4) trains on self-distilled questions in EN, RU, DE, JA (xl/ctw_rd.py KSETS[4]). T10 (translate-train) trains on EN, DE and RU. **seen** = a training language of that arm. Paired F3 (%), teacher-normalised in brackets. T7: Qwen seed 2 / Llama world A only.

| ℓ | T7 status | T7 F3 (tn) | T10 status | T10 F3 (tn), Qwen |
|---|---|---|---|---|
| EN | seen | 95 (95) / 100 (100) | seen | 95 (95) |
| DE | seen | 88 (89) / 96 (96) | seen | 94 (96) |
| FR | held out | 80 (95) / 92 (94) | held out | 76 (90) |
| ES | held out | 69 (81) / 86 (89) | held out | 68 (78) |
| RU | seen | 80 (86) / 96 (95) | seen | 95 (102) |
| ZH | held out | 91 (92) / 92 (91) | held out | 80 (81) |
| ZH-T | held out | 78 (91) / 87 (92) | held out | 66 (75) |
| TR | held out | 48 (69) / 74 (80) | held out | 33 (47) |
| HI | held out | 39 (65) / 73 (72) | held out | 34 (56) |
| AS | held out | 33 (62) / 75 (82) | held out | 28 (52) |
| UR | held out | 23 (57) / 72 (78) | held out | 19 (48) |

## DX10. Which neurons the change lands on (M7 overlap)

Share of the arm's top-1% changed MLP neurons that are LAPE language-specific neurons of ℓ, against the share expected at random (ratio > 1 = more than chance).

| model | arm | EN | DE | RU | HI | ZH | AS | TR |
|---|---|---|---|---|---|---|---|---|
| Qwen-7B | T1 | 0.93 | 0.98 | 1.00 | 1.00 | 0.93 | 1.03 | 1.01 |
| Qwen-7B | T4 | 0.96 | 1.02 | 0.97 | 1.00 | 0.93 | 1.01 | 1.00 |
| Qwen-7B | T5 | 0.94 | 0.98 | 0.98 | 0.91 | 0.95 | 0.95 | 0.97 |
| Qwen-7B | T12a | 0.97 | 0.99 | 1.01 | 0.98 | 0.95 | 0.98 | 0.98 |
| Qwen-7B | T12b | 0.95 | 0.98 | 0.96 | 1.02 | 0.97 | 1.03 | 0.99 |
| Llama-8B | T4 | 0.94 | 1.02 | 1.01 | 0.99 | 0.93 | 1.00 | 0.99 |
| Llama-8B | T5 | 0.94 | 1.01 | 0.98 | 0.94 | 0.99 | 0.97 | 1.00 |
| Llama-8B | T12a | 0.96 | 1.00 | 0.99 | 1.01 | 0.98 | 1.00 | 1.00 |
| Llama-8B | T12b | 0.97 | 1.01 | 1.00 | 1.03 | 0.98 | 1.01 | 0.99 |
| Qwen-7B | MEMIT | 0.62 | 0.55 | 0.57 | 0.70 | 2.08 | 0.88 | 0.91 |
| Qwen-7B | AlphaEdit | 0.90 | 0.67 | 0.79 | 0.76 | 1.13 | 0.82 | 0.78 |

## DX11. Seed-to-seed noise (Qwen)

T1: paired F3 (%) for seed 1 and seed 2 (P1, both worlds). T7: world A only (seed 1 trained only P1-A). |Δ| is the noise floor for comparing methods.

| ℓ | T1 F3 s1 | T1 F3 s2 | |Δ| | T1 F4 s1 | T1 F4 s2 | T7 F3 s1 (A) | T7 F3 s2 (A) | |Δ| |
|---|---|---|---|---|---|---|---|---|
| EN | 91 | 96 | 4 | 91 | 96 | 97 | 98 | 1 |
| DE | 42 | 46 | 4 | 67 | 72 | 93 | 95 | 2 |
| FR | 44 | 56 | 12 | 68 | 75 | 86 | 89 | 3 |
| ES | 30 | 34 | 4 | 75 | 78 | 78 | 85 | 7 |
| RU | 39 | 41 | 2 | 83 | 87 | 88 | 90 | 3 |
| ZH | 62 | 65 | 3 | 88 | 90 | 94 | 96 | 2 |
| ZH-T | 46 | 45 | 2 | 84 | 87 | 82 | 88 | 6 |
| TR | 17 | 20 | 3 | 40 | 46 | 63 | 66 | 4 |
| HI | 20 | 22 | 2 | 64 | 72 | 58 | 57 | 1 |
| AS | 24 | 22 | 3 | 64 | 58 | 57 | 54 | 3 |
| UR | 14 | 14 | 0 | 58 | 63 | 41 | 45 | 4 |

## DX12. What stands out (plain words, with numbers)

1. **The fact is found but not said, in every language and both models.** T1 picks the right English label (F4) 40–88% / 70–86% of the time outside English, but the right ℓ label (F3) only 14–62% / 39–65%. Among F3 failures, the share with F4 right is 31–73% / 59–79% (DX5).
2. **Years cross, words do not.** Years are written the same everywhere; T1's F3 on years is 66–87% in every language except Turkish on Qwen (40), while proper nouns fall to 5–6% in Assamese and Urdu on Qwen (DX3). The question is read; the word cannot be said.
3. **Qwen cannot write Indic answers even with the fact in the prompt.** Teacher F1: HI 24, AS 28, UR 16 (Llama 71, 30, 56); teacher F3 59 / 52 / 40 on Qwen. Part of Qwen's Indic gap is the base model, not the training, and teacher-normalised F1 can exceed 100 (DX1).
4. **Whether the parent can translate the value predicts the item.** In Assamese, Spearman r = +0.62 / +0.51 between translatability and T1's F3; more tokens per label, lower accuracy (r = −0.64 / −0.28; Hindi −0.47 on Qwen) (DX4).
5. **The weight change is spread out, but its English form sits at the top.** Qwen T1's ‖ΔW‖ is 2.3–5.0% per block across all blocks, but the English-label share of the change's logit lens is ~0 up to block 18 and 5.5–14.5% in blocks 22–26 (target labels 2.5–8.1%). Removing the change from blocks 0–7 drops EN F3 from 97 to 34; keeping only blocks 0–7 gives 61. The fact needs the lower blocks; the English word is written at the top (DX6).
6. **Correction to the 14:46 status summary (§2.5).** The T9 numbers quoted there (EN 77 / 74 / 94) mixed in the 2×-step reruns. At equal steps, paired: EN 77 / 64 / 68 and RU 28 / 14 / 7, so the bottom third transfers best. At 2× steps (world A) the top third reaches EN 96 but RU only 32 (DX7).
7. **Multilingual training reaches the trained languages and their neighbours, not Indic.** T10 (EN, DE, RU): RU 95 (teacher-normalised 102), FR 76, but HI 34, AS 28, UR 19. T7 (RD-K4): HI 39 / 73. When T7 fails F1 in HI, AS or UR on Qwen, it often writes nothing usable: 38–52% empty or other, against 14–35% for T1 (DX2, DX9).
8. **Qwen's Indic languages barely enter the shared meaning layers.** Bridge width / peak: HI 18% / 52 vs Llama 59% / 97; AS 14% / 20 vs 34% / 59. Llama also transfers more (T1 F3 HI 20 vs 46). Width is relative to each language's own peak; see the Chinese caveat in DX8.
9. **LoRA changes do not land on language-specific neurons.** For every LoRA arm and language, the overlap ratio is 0.91–1.03, i.e. chance. MEMIT's top neurons on Qwen are 2.08× enriched for Chinese neurons; this is unexplained (DX10).
10. **Noise floor.** T1 seed 1 vs seed 2 differ by 0–4 points, except French (12); T7 by 1–7 points. Method differences below about 5 points are within seed noise (DX11).
11. **Measurement caveats.**
    - Judge v2 counts Hindi spellings without the nukta as wrong (6 of 400 Llama HI F1 outputs, ≤ 1.5 points).
    - F5–F7, F9, M2 and edit locality are under repair (Part R) and are not used here.
