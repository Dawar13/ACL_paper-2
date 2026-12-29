# Phase 1 Part D: diagnosis for Reading-Slot Memory

Diagnosis only (no Phase 1C, no Part M). Numbers from reports/diag/<model>.json (copies of runs/diag/<model>/diag.json; l8.json merges the D10 rerun); rules in reports/DECISIONS_LOG.md (29 Dec 20:48 UTC).

## Pre-registered questions

| Q | Question | Test | Result | Consequence for the final method |
|---|---|---|---|---|
| Q1 | Is a fact read only inside a narrow window of blocks, in every model? | D2 | Qwen2.5-1.5B [20,24) of 28 (71.4–85.7% of depth); Qwen2.5-7B [22,23) of 28 (78.6–82.1% of depth); Llama-3.1-8B [18,23) of 32 (56.2–71.9% of depth). Cross-check in D3 (exact slots, mean non-EN recovery): Qwen2.5-1.5B 52.4% in the D2 window vs 56.8% in all blocks; Qwen2.5-7B 15.5% in the D2 window vs 100.5% in all blocks; Llama-3.1-8B 15.7% in the D2 window vs 95.7% in all blocks | Yes by the D2 rule: slots only in the per-model D2 window. The D3 cross-check disagrees for Qwen2.5-7B, Llama-3.1-8B: slots in the D2 window alone recover far less than slots in all blocks |
| Q2 | Do exact slots reproduce reading the fact from the prompt? | D3 | Qwen2.5-1.5B: standalone 68.1% at [16,24), in-prompt 63.0% at [20,24) (mean non-EN recovery); Qwen2.5-7B: standalone 100.5% at [0,28), in-prompt 18.4% at [22,23) (mean non-EN recovery); Llama-3.1-8B: standalone 95.7% at [0,32), in-prompt 11.7% at [18,23) (mean non-EN recovery) | Qwen2.5-1.5B: both < 90%: the method is dropped for this model; Qwen2.5-7B: the core holds; Llama-3.1-8B: the core holds |
| Q3 | Which position scheme and fact format work best? | D3, D4 | Qwen2.5-1.5B: format TRIPLE, scheme PAR; Qwen2.5-7B: format TRIPLE, scheme PAR; Llama-3.1-8B: format TRIPLE, scheme SEQ. The scheme is chosen at bank 400, where SEQ and PAR are both at closed-book level for Qwen2.5-1.5B, Qwen2.5-7B, Llama-3.1-8B, so the scheme choice carries no signal | Fixed for Part M: format TRIPLE, scheme PAR (main model) |
| Q4 | Do 400 and 1,600 facts in one bank keep ≥ 90% of single-fact accuracy? | D4 | Qwen2.5-1.5B 400: 12.8% of single-fact accuracy; Qwen2.5-1.5B 1600: 12.4% of single-fact accuracy; Qwen2.5-7B 400: 8.9% of single-fact accuracy; Llama-3.1-8B 400: 9.0% of single-fact accuracy | No: Part M trains with the full bank present; adds top-k slot selection (1,600 collapses) |
| Q5 | Do trained compressed slots keep ≥ 80% of the exact slots' gain in RU and ZH? | D5 | Undetermined: the exact P1 bank (400 facts) itself has no gain over closed book (paired: RU 0.0, ZH 0.0; the Q4 collapse), so there is no gain to keep. 2-slot compressed slots: paired RU 0.0, ZH 0.0 | Not decidable from this run (the pre-registered test needs a working exact bank) |
| Q6 | Does reading an English edit work on real facts (target-language questions)? | D6 | Qwen2.5-1.5B: teacher efficacy 88.1%, exact slots reach 28.3% of the teacher's gain; Qwen2.5-7B: teacher efficacy 76.3%, exact slots reach 85.3% of the teacher's gain; Llama-3.1-8B: teacher efficacy 42.8%, exact slots reach 106.4% of the teacher's gain | Qwen2.5-1.5B: < 90% of the real-data ceiling; Qwen2.5-7B: < 90% of the real-data ceiling; Llama-3.1-8B: ≥ 90% of the real-data ceiling |
| Q7 | Does it still work when the question writes the name in another script? | D7 | Drop (points, Latin → transliterated name, exact slots): RU -1.3, HI 2.4, ZH -2.0 | No large drop |
| Q8 | Does the teacher itself answer in English? | D8 | 1.5B teacher union fidelity (share whose top label over target + English labels is a target label): DE 72.5%, RU 39.4%, HI 18.1%, FR 40.2%, ZH 88.1%, ES 36.8%. Free-generation target-script rate: DE 80.0%, RU 53.0%, HI 17.0%, FR 80.0%, ZH 67.0%, ES 80.0% (year answers are digits and never count, about 20% of the sample, so the maximum is about 80%; for Latin-script languages the rate cannot tell English from the target language) | < 90% in DE, RU, HI, FR, ZH, ES: Part M adds a target-language instruction to the teacher |
| Q9 | Does the bank change answers about entities not in it? | D9 | Split D (not in the 400-fact bank), bank vs parent. Closed-book accuracy (chance level, about 9%): EN -1.0, DE +0.3, RU +1.0, HI +0.2, FR +1.0, ZH -0.2, ES -0.2; predictions changed: EN 74.5%, DE 92.8%, RU 92.0%, HI 65.5%, FR 92.8%, ZH 81.0%, ES 78.8%; fact supplied in the prompt: EN -3.5, DE -14.3 (time cap: 1.5 min left; perplexity and the other supplied-fact languages not reached) | > 2 points: Part M adds a gate on slot attention |
| Q10 | Does plain LoRA fail off English on a 7B model and a second family? | D10 | Llama-3.1-8B (150 steps, EN held-out 96.9): EN 96.2, DE 62.0, RU 61.5, HI 41.8, FR 57.2, ZH 52.5; Qwen2.5-7B: not measured (D10 code bug, the VM was deleted before the fix) | Yes for the second family (Llama-3.1-8B); scale (7B) not measured |

Run status per model:

| Model | Status | Controller minutes | Steps reached |
|---|---|---|---|
| Qwen2.5-1.5B | DONE (time cap reached) | 60.5 | T5, D2, D3, D4, D8, D5, D6, D7, D9 |
| Qwen2.5-7B | DONE | 31.3 | T5, D2, D3, D6, D10, D4, D8 |
| Llama-3.1-8B | DONE (D4 partial) | 46.4 | T5, D2, D3, D6, D10, D4 |

## T5 scorer sanity

| Model | Teacher EN acc (50) | Scorer vs HF (FP32 max diff) | T1 on GPU | Result |
|---|---|---|---|---|
| Qwen2.5-1.5B | 100.0 | 0.000149 | 0.000179 | pass |
| Qwen2.5-7B | 100.0 | 8.2e-05 | 0.000103 | pass |
| Llama-3.1-8B | 100.0 | 8.49e-05 | 6.77e-05 | pass |

## D2 Where is the fact read?

Blocking the fact from the final prompt and answer positions outside a window; retention = share of the teacher's correct answers kept.

**Qwen2.5-1.5B** (28 blocks): t* = EN 23, RU 24, ZH 23; chosen window [20,24).

| Window | EN | RU | ZH |
|---|---|---|---|
| [0,24) | 100.0 | 98.0 | 100.0 |
| [2,24) | 100.0 | 98.0 | 100.0 |
| [4,24) | 100.0 | 98.3 | 100.0 |
| [6,24) | 100.0 | 98.3 | 99.7 |
| [8,24) | 100.0 | 98.8 | 98.9 |
| [10,24) | 100.0 | 98.8 | 98.9 |
| [12,24) | 100.0 | 97.4 | 98.9 |
| [14,24) | 100.0 | 96.8 | 98.9 |
| [16,24) | 100.0 | 96.7 | 95.2 |
| [18,24) | 100.0 | 95.8 | 98.9 |
| [20,24) | 100.0 | 94.8 | 98.9 |
| [22,24) | 99.5 | 84.5 | 98.4 |
| [0,28) | 100.0 | 100.0 | 100.0 |

**Qwen2.5-7B** (28 blocks): t* = EN 23, RU 23, ZH 23; chosen window [22,23).

| Window | EN | RU | ZH |
|---|---|---|---|
| [0,23) | 100.0 | 100.0 | 99.2 |
| [2,23) | 100.0 | 100.0 | 99.2 |
| [4,23) | 100.0 | 99.8 | 99.2 |
| [6,23) | 100.0 | 99.2 | 99.2 |
| [8,23) | 100.0 | 99.2 | 99.2 |
| [10,23) | 100.0 | 99.2 | 99.2 |
| [12,23) | 100.0 | 99.2 | 99.2 |
| [14,23) | 100.0 | 99.2 | 99.2 |
| [16,23) | 100.0 | 97.9 | 98.5 |
| [18,23) | 100.0 | 97.9 | 98.0 |
| [20,23) | 100.0 | 98.7 | 98.2 |
| [22,23) | 100.0 | 99.2 | 98.8 |
| [0,28) | 100.0 | 100.0 | 100.0 |

**Llama-3.1-8B** (32 blocks): t* = EN 16, RU 23, ZH 20; chosen window [18,23).

| Window | EN | RU | ZH |
|---|---|---|---|
| [0,23) | 100.0 | 90.0 | 99.8 |
| [2,23) | 100.0 | 90.5 | 99.8 |
| [4,23) | 100.0 | 90.0 | 99.8 |
| [6,23) | 100.0 | 89.2 | 100.0 |
| [8,23) | 100.0 | 94.0 | 100.0 |
| [10,23) | 100.0 | 94.8 | 100.0 |
| [12,23) | 100.0 | 97.0 | 100.0 |
| [14,23) | 100.0 | 96.8 | 99.8 |
| [16,23) | 100.0 | 95.5 | 99.0 |
| [18,23) | 100.0 | 90.5 | 96.7 |
| [20,23) | 99.0 | 81.5 | 81.2 |
| [22,23) | 94.8 | 75.2 | 60.6 |
| [0,32) | 100.0 | 100.0 | 100.0 |

## D3 Do exact slots work?

Single fact in the bank (the item's own fact), SEQ.

**Qwen2.5-1.5B** (item accuracy, recovery of the teacher's gain in brackets)

| Config | EN | DE | RU | HI | FR | ZH | ES |
|---|---|---|---|---|---|---|---|
| closed book → teacher | 9.6 → 100.0 | 6.0 → 93.9 | 7.6 → 84.2 | 8.2 → 44.6 | 6.6 → 92.4 | 10.4 → 98.1 | 6.9 → 90.5 |
| TRIPLE/standalone/[20,24) | 88.8 (87.6%) | 50.2 (50.3%) | 47.5 (52.1%) | 17.6 (25.8%) | 57.5 (59.3%) | 68.0 (65.7%) | 58.2 (61.4%) |
| TRIPLE/standalone/[18,24) | 89.1 (87.9%) | 57.0 (58.0%) | 51.7 (57.6%) | 21.0 (35.2%) | 60.8 (63.2%) | 69.5 (67.4%) | 60.2 (63.8%) |
| TRIPLE/standalone/[16,24) | 94.9 (94.4%) | 63.6 (65.5%) | 60.0 (68.4%) | 24.4 (44.5%) | 76.1 (81.0%) | 72.9 (71.3%) | 71.9 (77.8%) |
| TRIPLE/standalone/[0,28) | 85.6 (84.1%) | 53.1 (53.6%) | 49.0 (54.0%) | 22.1 (38.2%) | 57.5 (59.3%) | 76.6 (75.5%) | 57.2 (60.2%) |
| TRIPLE/in_prompt/[20,24) | 89.5 (88.4%) | 58.9 (60.2%) | 57.6 (65.3%) | 25.4 (47.3%) | 62.4 (65.0%) | 74.0 (72.5%) | 63.5 (67.7%) |
| SENTENCE/standalone/[20,24) | 86.4 (85.0%) | 46.2 (45.7%) | 44.2 (47.8%) | 17.5 (25.5%) | 58.0 (59.9%) | 70.5 (68.5%) | 54.0 (56.3%) |
| SENTENCE/standalone/[18,24) | 90.8 (89.8%) | 50.9 (51.1%) | 47.8 (52.5%) | 18.9 (29.4%) | 59.6 (61.8%) | 70.8 (68.9%) | 59.0 (62.3%) |
| SENTENCE/standalone/[16,24) | 96.5 (96.1%) | 60.0 (61.4%) | 60.5 (69.1%) | 22.8 (40.1%) | 75.4 (80.2%) | 76.2 (75.0%) | 70.5 (76.1%) |
| SENTENCE/standalone/[0,28) | 94.5 (93.9%) | 61.5 (63.1%) | 58.0 (65.8%) | 26.9 (51.4%) | 68.5 (72.1%) | 83.1 (82.9%) | 63.6 (67.8%) |

**Qwen2.5-7B** (item accuracy, recovery of the teacher's gain in brackets)

| Config | EN | DE | RU | HI | FR | ZH |
|---|---|---|---|---|---|---|
| closed book → teacher | 9.1 → 100.0 | 9.0 → 98.8 | 7.2 → 97.5 | 8.1 → 76.2 | 8.1 → 92.4 | 7.6 → 100.0 |
| TRIPLE/standalone/[22,23) | 30.0 (23.0%) | 22.0 (14.5%) | 22.5 (16.9%) | 14.5 (9.4%) | 23.0 (17.7%) | 25.2 (19.0%) |
| TRIPLE/standalone/[20,23) | 36.6 (30.3%) | 24.6 (17.4%) | 33.2 (28.8%) | 16.1 (11.7%) | 26.8 (22.2%) | 40.0 (35.1%) |
| TRIPLE/standalone/[18,23) | 61.5 (57.6%) | 46.5 (41.8%) | 54.2 (52.0%) | 22.5 (21.1%) | 50.4 (50.2%) | 57.4 (53.9%) |
| TRIPLE/standalone/[0,28) | 100.0 (100.0%) | 98.8 (100.0%) | 96.9 (99.3%) | 78.4 (103.2%) | 92.8 (100.5%) | 99.6 (99.6%) |
| TRIPLE/in_prompt/[22,23) | 32.6 (25.9%) | 24.0 (16.7%) | 22.0 (16.4%) | 20.4 (18.1%) | 23.4 (18.1%) | 28.5 (22.6%) |
| SENTENCE/standalone/[22,23) | 31.9 (25.1%) | 23.2 (15.8%) | 28.7 (23.8%) | 16.1 (11.7%) | 23.5 (18.3%) | 28.9 (23.1%) |
| SENTENCE/standalone/[20,23) | 43.5 (37.8%) | 26.9 (19.9%) | 44.4 (41.2%) | 18.1 (14.7%) | 28.9 (24.7%) | 48.1 (43.8%) |
| SENTENCE/standalone/[18,23) | 70.6 (67.7%) | 52.4 (48.3%) | 61.1 (59.7%) | 25.0 (24.8%) | 57.0 (58.0%) | 61.8 (58.7%) |
| SENTENCE/standalone/[0,28) | 100.0 (100.0%) | 98.8 (100.0%) | 97.0 (99.4%) | 75.5 (99.0%) | 89.1 (96.1%) | 100.0 (100.0%) |

**Llama-3.1-8B** (item accuracy, recovery of the teacher's gain in brackets)

| Config | EN | DE | RU | HI | FR | ZH |
|---|---|---|---|---|---|---|
| closed book → teacher | 8.5 → 100.0 | 9.9 → 100.0 | 8.1 → 100.0 | 8.5 → 96.8 | 9.6 → 97.9 | 8.0 → 99.4 |
| TRIPLE/standalone/[18,23) | 25.0 (18.0%) | 20.9 (12.2%) | 22.5 (15.7%) | 22.9 (16.3%) | 27.9 (20.7%) | 20.6 (13.8%) |
| TRIPLE/standalone/[16,23) | 52.5 (48.1%) | 39.9 (33.3%) | 38.4 (33.0%) | 47.2 (43.8%) | 41.5 (36.1%) | 44.0 (39.4%) |
| TRIPLE/standalone/[14,23) | 80.0 (78.1%) | 77.4 (74.9%) | 73.0 (70.6%) | 75.1 (75.4%) | 69.6 (68.0%) | 77.1 (75.6%) |
| TRIPLE/standalone/[0,32) | 100.0 (100.0%) | 99.0 (98.9%) | 94.6 (94.1%) | 88.9 (91.1%) | 96.9 (98.9%) | 95.1 (95.3%) |
| TRIPLE/in_prompt/[18,23) | 19.5 (12.0%) | 17.1 (8.0%) | 17.4 (10.1%) | 21.5 (14.7%) | 24.4 (16.8%) | 16.2 (9.0%) |
| SENTENCE/standalone/[18,23) | 23.2 (16.1%) | 19.6 (10.8%) | 20.6 (13.6%) | 22.9 (16.3%) | 26.1 (18.7%) | 19.0 (12.0%) |
| SENTENCE/standalone/[16,23) | 52.6 (48.2%) | 40.8 (34.3%) | 36.5 (30.9%) | 47.1 (43.7%) | 40.9 (35.4%) | 45.1 (40.6%) |
| SENTENCE/standalone/[14,23) | 79.6 (77.7%) | 75.5 (72.8%) | 71.0 (68.4%) | 74.6 (74.9%) | 66.0 (63.9%) | 74.0 (72.2%) |
| SENTENCE/standalone/[0,32) | 99.6 (99.6%) | 96.2 (95.8%) | 90.4 (89.6%) | 80.1 (81.1%) | 88.9 (89.8%) | 93.8 (93.9%) |

## D4 Bank scale

Banks of 1, 4, 100, 400 and 1,600 facts, SEQ vs PAR, at the D3 window.

**Qwen2.5-1.5B** (item accuracy, recovery of the teacher's gain in brackets)

| Config | EN | DE | RU | FR | ZH |
|---|---|---|---|---|---|
| closed book → teacher | 9.6 → 100.0 | 6.0 → 93.9 | 7.6 → 84.2 | 6.6 → 92.4 | 10.4 → 98.1 |
| bank1/SEQ | 94.9 (94.4%) | 63.6 (65.5%) | 60.0 (68.4%) | 76.1 (81.0%) | 72.9 (71.3%) |
| bank4/SEQ | 88.6 (87.4%) | 54.8 (55.5%) | 48.9 (53.9%) | 68.0 (71.6%) | 57.2 (53.4%) |
| bank4/PAR | 88.4 (87.2%) | 56.1 (57.0%) | 48.1 (52.9%) | 67.1 (70.5%) | 57.0 (53.1%) |
| bank100/SEQ | 15.1 (6.1%) | 10.5 (5.1%) | 10.1 (3.3%) | 13.1 (7.6%) | 13.5 (3.5%) |
| bank100/PAR | 13.1 (3.9%) | 9.8 (4.3%) | 9.6 (2.6%) | 11.8 (6.1%) | 12.9 (2.9%) |
| bank400/SEQ | 10.6 (1.1%) | 8.9 (3.3%) | 7.1 (-0.7%) | 10.0 (4.0%) | 11.1 (0.8%) |
| bank400/PAR | 10.2 (0.7%) | 8.4 (2.7%) | 9.5 (2.5%) | 9.4 (3.3%) | 9.4 (-1.1%) |
| bank1600/SEQ | 11.0 (1.5%) | 8.2 (2.5%) | 9.6 (2.6%) | 10.0 (4.0%) | 9.8 (-0.7%) |
| bank1600/PAR | 9.8 (0.2%) | 8.6 (3.0%) | 8.4 (1.0%) | 9.4 (3.3%) | 9.4 (-1.1%) |
| prompt400/reference | 81.1 (79.1%) | 62.4 (64.2%) | 48.0 (52.7%) | 58.4 (60.4%) | 70.1 (68.1%) |

Interference (share of answers that are another bank entity's value, same relation): bank4/SEQ 0.0/0.0/0.0/0.0/0.0; bank4/PAR 0.0/0.0/0.0/0.0/0.0; bank100/SEQ 81.8/80.4/76.6/82.6/76.5; bank100/PAR 81.1/82.4/80.8/76.6/78.0; bank400/SEQ 88.1/91.1/91.9/84.9/85.2; bank400/PAR 83.8/88.0/87.0/82.8/89.9; bank1600/SEQ 89.0/91.8/90.4/90.0/90.2; bank1600/PAR 90.2/91.4/91.6/90.6/90.6; prompt400/reference –/–/–/–/–

**Qwen2.5-7B** (item accuracy, recovery of the teacher's gain in brackets)

| Config | EN | DE | RU | FR | ZH |
|---|---|---|---|---|---|
| closed book → teacher | 9.1 → 100.0 | 9.0 → 98.8 | 7.2 → 97.5 | 8.1 → 92.4 | 7.6 → 100.0 |
| bank1/SEQ | 100.0 (100.0%) | 98.8 (100.0%) | 96.9 (99.3%) | 92.8 (100.5%) | 99.6 (99.6%) |
| bank400/SEQ | 8.8 (-0.3%) | 8.4 (-0.7%) | 8.1 (1.0%) | 9.1 (1.2%) | 8.9 (1.4%) |
| bank400/PAR | 8.5 (-0.7%) | 8.4 (-0.7%) | 8.6 (1.6%) | 9.0 (1.1%) | 8.8 (1.3%) |
| prompt400/reference | 97.1 (96.8%) | 89.2 (89.3%) | 88.4 (89.9%) | 80.6 (86.0%) | 93.8 (93.3%) |

Interference (share of answers that are another bank entity's value, same relation): bank400/SEQ 91.2/91.6/91.9/90.9/91.1; bank400/PAR 91.4/91.6/91.4/91.0/91.2; prompt400/reference –/–/–/–/–

**Llama-3.1-8B** (item accuracy, recovery of the teacher's gain in brackets)

| Config | EN | DE | RU | FR | ZH |
|---|---|---|---|---|---|
| closed book → teacher | 8.5 → 100.0 | 9.9 → 100.0 | 8.1 → 100.0 | 9.6 → 97.9 | 8.0 → 99.4 |
| bank1/SEQ | 100.0 (100.0%) | 99.0 (98.9%) | 94.6 (94.1%) | 96.9 (98.9%) | 95.1 (95.3%) |
| bank400/SEQ | 8.5 (0.0%) | 8.4 (-1.7%) | 9.1 (1.1%) | 8.9 (-0.8%) | 8.8 (0.9%) |
| bank400/PAR | 9.0 (0.5%) | 8.5 (-1.6%) | – (–%) | – (–%) | – (–%) |

Interference (share of answers that are another bank entity's value, same relation): bank400/SEQ 91.5/91.6/90.9/91.1/91.2; bank400/PAR 91.0/91.5/–/–/–

## D5 Compressed slots (1.5B, P1 bank, changed facts paired; share of the exact slots' gain in brackets)

| Slots | EN | DE | RU | FR | ZH |
|---|---|---|---|---|---|
| closed book | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| teacher | 99.8 [99.2, 100.0] | 84.2 [80.0, 88.5] | 73.2 [67.8, 78.2] | 84.0 [79.2, 88.5] | 95.2 [92.2, 98.0] |
| exact P1 bank | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2_slot | 0.8 [0.0, 1.8] (–%) | 0.0 [0.0, 0.0] (–%) | 0.0 [0.0, 0.0] (–%) | 0.2 [0.0, 0.8] (–%) | 0.0 [0.0, 0.0] (–%) |
| 1_slot | skipped (time) |  |  |  |  |

## D6 Real edits (BMIKE-53 CounterFact part)

Efficacy = share of queries with log P(new) > log P(old), both in the query language.

**Qwen2.5-1.5B**

| Lang | Closed | Teacher | Slots (single) | Slots (bank 300) | Share of teacher gain | Gen EM teacher / slots |
|---|---|---|---|---|---|---|
| EN | 15.3 | 85.3 | 41.3 | 39.0 | 37.1 | 78.0 / 23.5 |
| DE | 21.0 | 93.3 | 36.7 | 42.7 | 21.7 | 68.5 / 11.5 |
| RU | 25.3 | 91.0 | 48.0 | 41.0 | 34.6 | 51.5 / 10.0 |
| HI | 44.7 | 80.3 | 52.3 | 46.7 | 21.3 | 6.5 / 1.5 |
| FR | 20.7 | 87.0 | 43.0 | 38.0 | 33.6 | 57.0 / 13.0 |
| ZH | 27.3 | 86.3 | 47.0 | 47.7 | 33.4 | 54.0 / 19.0 |
| ES | 22.7 | 90.7 | 39.7 | 45.7 | 25.0 | 60.0 / 17.0 |

**Qwen2.5-7B**

| Lang | Closed | Teacher | Slots (single) | Slots (bank 300) | Share of teacher gain | Gen EM teacher / slots |
|---|---|---|---|---|---|---|
| EN | 6.7 | 74.0 | 67.7 | 53.3 | 90.6 | 66.5 / 65.5 |
| DE | 11.0 | 80.3 | 67.0 | 52.7 | 80.8 | 59.0 / 46.5 |
| RU | 18.0 | 79.3 | 70.0 | 48.3 | 84.8 | 52.5 / 45.5 |
| HI | 29.3 | 79.0 | 71.0 | 46.3 | 83.9 | 30.5 / 27.5 |
| FR | 11.3 | 75.0 | 66.0 | 47.7 | 85.9 | 50.0 / 43.5 |
| ZH | 22.0 | 72.0 | 67.3 | 45.3 | 90.6 | 37.5 / 45.5 |
| ES | 14.0 | 72.3 | 64.0 | 53.7 | 85.8 | 41.5 / 39.0 |

**Llama-3.1-8B**

| Lang | Closed | Teacher | Slots (single) | Slots (bank 300) | Share of teacher gain | Gen EM teacher / slots |
|---|---|---|---|---|---|---|
| EN | 5.7 | 34.7 | 45.3 | 59.7 | 136.6 | 27.0 / 33.5 |
| DE | 6.7 | 43.3 | 42.0 | 59.0 | 96.4 | 32.0 / 25.5 |
| RU | 17.7 | 41.7 | 45.3 | 58.0 | 115.0 | 31.0 / 21.0 |
| HI | 20.3 | 47.7 | 48.0 | 59.0 | 101.1 | 28.5 / 26.0 |
| FR | 7.0 | 39.7 | 42.7 | 49.0 | 109.2 | 21.0 / 23.0 |
| ZH | 20.7 | 50.7 | 47.3 | 53.7 | 88.7 | 40.0 / 28.5 |
| ES | 7.7 | 33.7 | 41.0 | 51.7 | 128.1 | 22.5 / 21.5 |

## D7 Transliterated names (1.5B, item accuracy; Latin = the D3/base numbers on all facts, translit = facts whose name has a transliteration)

| Lang | Facts | Teacher Latin | Teacher translit | Slots Latin | Slots translit | Slots drop (points) |
|---|---|---|---|---|---|---|
| RU | 400 | 84.2 | 85.0 | 60.0 | 61.3 | -1.3 |
| HI | 400 | 44.6 | 44.4 | 24.4 | 22.0 | 2.4 |
| ZH | 360 | 98.1 | 97.6 | 72.9 | 74.9 | -2.0 |

## D8 Does the teacher answer in English?

**Qwen2.5-1.5B** (free generation, 12 tokens)

| Lang | Teacher EM | Teacher target script % | Slots EM | Slots target script % | Teacher fidelity summed / norm |
|---|---|---|---|---|---|
| EN | 100.0 | 80.0 | 82.0 | 80.0 | – / – |
| DE | 64.0 | 80.0 | 38.5 | 80.0 | 72.5 / 77.5 |
| RU | 53.5 | 53.0 | 34.5 | 73.5 | 39.4 / 65.6 |
| HI | 13.0 | 17.0 | 13.5 | 55.5 | 18.1 / 75.6 |
| FR | 80.5 | 80.0 | 55.0 | 80.0 | 40.2 / 49.0 |
| ZH | 84.5 | 67.0 | 33.5 | 94.0 | 88.1 / 86.9 |
| ES | 63.5 | 80.0 | 44.0 | 80.0 | 36.8 / 54.8 |

**Qwen2.5-7B** (free generation, 12 tokens)

| Lang | Teacher EM | Teacher target script % | Slots EM | Slots target script % | Teacher fidelity summed / norm |
|---|---|---|---|---|---|
| EN | 100.0 | 88.0 | 100.0 | 88.0 | – / – |
| DE | 73.0 | 88.0 | 72.0 | 88.0 | 70.7 / 70.7 |
| RU | 69.0 | 61.5 | 68.0 | 59.5 | 55.7 / 69.3 |
| HI | 24.0 | 35.5 | 32.0 | 48.0 | 26.7 / 40.3 |
| FR | 77.0 | 88.0 | 72.5 | 87.5 | 39.1 / 45.5 |
| ZH | 73.5 | 63.5 | 77.0 | 67.0 | 79.0 / 77.8 |

## D9 Locality (1.5B, 400-fact bank present, split D facts not in the bank)

| Lang | Parent acc | With bank | Predictions changed % | Supplied parent | Supplied with bank | PPL ratio |
|---|---|---|---|---|---|---|
| EN | 10.8 | 9.8 | 74.5 | 100.0 | 96.5 | – |
| DE | 9.2 | 9.5 | 92.8 | 99.5 | 85.2 | – |
| RU | 8.5 | 9.5 | 92.0 | – | – | – |
| HI | 9.8 | 10.0 | 65.5 | – | – | – |
| FR | 7.8 | 8.8 | 92.8 | – | – | – |
| ZH | 9.0 | 8.8 | 81.0 | – | – | – |
| ES | 9.2 | 9.0 | 78.8 | – | – | – |

## D10 Plain LoRA on bigger models (P1 changed facts, paired)

Qwen2.5-7B: not run.

**Llama-3.1-8B**: 150 steps, English held-out 96.9

| Lang | Teacher | LoRA closed book | Gap beyond the test's own loss |
|---|---|---|---|
| EN | 100.0 [100.0, 100.0] | 96.2 [93.5, 98.5] | – |
| DE | 99.5 [98.8, 100.0] | 62.0 [55.8, 68.2] | 33.8 [27.5, 40.0] |
| RU | 99.8 [99.2, 100.0] | 61.5 [54.8, 68.2] | 34.5 [28.2, 41.0] |
| HI | 94.5 [91.5, 97.2] | 41.8 [35.5, 47.8] | 49.0 [43.0, 55.8] |
| FR | 96.8 [95.0, 98.2] | 57.2 [50.2, 64.0] | 35.8 [28.7, 42.8] |
| ZH | 99.5 [98.5, 100.0] | 52.5 [46.0, 59.2] | 43.2 [36.8, 50.0] |

## Cost per VM

| VM | Billed minutes |
|---|---|
| d-qwen15 (641011) | 65 |
| d-qwen7 (641012) | 39 |
| d-llama8 (641013) | 51 |
| total | 155 (2.58 H200-hours; cap 3.5) |

## Figures

![G1_window.png](figures/diag/G1_window.png)
![G2_bank.png](figures/diag/G2_bank.png)
![G3_compress.png](figures/diag/G3_compress.png)
![G4_real_edits.png](figures/diag/G4_real_edits.png)
