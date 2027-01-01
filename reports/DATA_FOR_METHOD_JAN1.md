# Data for the method, 1 Jan 2027 (answers reports/DATA_REQUEST_JAN1_INSTRUCTION.md)

Saved files only; no GPU. Paired accuracy on P1 changed facts unless marked; entity-clustered bootstrap (2,000 draws, seed 270129). Both models side by side (Qwen-7B | Llama-8B) unless a table is per model. Source: xl_out/study/results/results.json and the per-item files in 1.1.

## 1. Inventory
**1.1 Saved per-item files** (310 files, 120 MB; `xl_out/study/<vm>/x/runs/study/<vm>/pred/<model>_<kind>_<arm>[_<state>].jsonl.gz`). `bat` = F1/F3/F4 in all 11 languages per state (Core states also F2 in the 7 main languages, F5–F9, F10); Part D retrains (vq-a/vl-a) ran EN + D2 languages only (EN DE RU HI ZH AS UR). Arms × models as in section 2. Kinds (model@folder): **bat** l8@l8-abl, l8@l8-core, l8@vl-a, l8@vl-b, mistral@vl-b, q14@vq-b, q15@vq-b, q7@c-edit, q7@q7-abl, q7@q7-core, q7@vq-a, q7@vq-b; **c2** l8@l8-abl, l8@vl-a, l8@vl-b, q7@c-edit, q7@vq-b; **c2loc** l8@vl-b, q7@vq-b; **d2** l8@vl-a, l8@vl-b, q7@vq-a, q7@vq-b; **d2h1** l8@vl-a, q7@vq-a; **d4** l8@vl-a, l8@vl-b, q7@vq-a, q7@vq-b; **ecl** l8@vl-b, q7@vq-b; **full** l8@l8-abl, l8@l8-core, q7@q7-abl, q7@q7-core; **l8** l8@l8-abl, l8@l8-core, l8@vl-a; **m1** l8@l8-abl, l8@l8-core, l8@vl-a, q7@q7-abl, q7@q7-core, q7@vq-a; **m10** l8@vl-a, q7@vq-a; **m2** l8@l8-abl, l8@l8-core, q7@q7-abl, q7@q7-core; **native** l8@l8-core, l8@vl-a, q7@q7-core, q7@vq-a; **q7** q7@q7-abl, q7@q7-core, q7@vq-a.

**1.2 Adapters on the laptop** (LoRA r16, all blocks; tar of the PEFT folder; sha256 in each folder's SHA256SUMS): `l8_T1_P1A` 168 MB; `l8_T1_P1B` 168 MB; `l8_T7_P1A` 168 MB; `l8_T7_P1B` 168 MB; `q7_T1_P1A` 162 MB; `q7_T1_P1B` 162 MB; `q7_T7_P1A` 162 MB; `q7_T7_P1B` 162 MB. Total 1.32 GB. No T3, T7+HI or T10-all adapters were kept (v5 kept T1/T7 only). **1.3 G5c translatability and G5a tokens per label**: present for both models (`geo/x/runs/study/geo/G_<m>/G/g5_items.json`), per pool value × language: AS 111, DE 126, ES 126, FR 126, HI 126, RU 126, TR 126, UR 126, ZH 126, ZH-HANT 126 values (AS: 15 pool values have no Assamese label). EN is the source. Per item: label, n_tok, n_tok_en, Jaccard, the parent's translation, translatable.

**1.4 Recipes** (xl/study/train.py ARMS; LoRA r16 α32, dropout 0, q/k/v/o/gate/up/down, AdamW, batch 32, clip 1, warm-up over 8 planned epochs; P1 = 200 facts per world, 6 training phrasings per fact)

| arm | data | steps | lr | loss / targets |
|---|---|---|---|---|
| T1 | EN questions, 6 phrasings per fact (1,200 examples) | 150 (4 epochs) | 2e-4 | answer-only CE on the English label |
| RD-K4 (T7) | parent self-translations of the 6 EN phrasings into EN RU DE JA (held-out templates excluded): 1 example per fact × language × phrasing (≤ 24 per fact) | 300 | 2e-4 | full-vocab KL(teacher‖student) at the answer positions + 0.1·KL_keep. Teacher = frozen parent, prompt = EN fact line + question + 'Answer in {language}.', greedy ≤ 16 tokens |
| T7+HI | RD with K = 5: EN RU DE JA HI | 300 | 2e-4 | as RD |
| T10 | translate-train: EN + DE + RU questions (NLLB) with Wikidata labels | 300 | 1e-4, FP32 (Qwen) | answer-only CE |
| T10-all | T10 into DE TR RU HI ZH AS (study assets) | 584 (T10's epochs) | 1e-4, FP32 | answer-only CE |
| T3 / T14 | T1 with Russian questions and labels / T1 + 10 paraphrases per fact | 150 | 2e-4 | answer-only CE (RU label / EN label) |

**1.5 Measured costs** (billed minutes on 1×H200, from each VM's study.json; arm rows = training only / training + Core battery)

| item | Qwen-7B | Llama-8B |
|---|---|---|
| T1 | 0.6 / 3.8–6.3 | 0.7 / 4.3–6.8 |
| T7 | 4.3 / 5.9–6.6 | 4.4 / 6.2–7.1 |
| T7HI | 4.2 / 6.3 | 4.2 / 6.7 |
| T10-all | 3.5 / 6.0 | 4.0 / 6.6 |
| T3 | 0.6 / 4.0 | 0.7 / 4.6 |
| Core battery per state: 11 langs (+F2 on Core) / EN + D2 langs only | 5.7 / 3.1 | 6.1 / 3.6 |
| D2, one arm (4 tests, 6 langs, 200 facts) | 5.1–6.7 | 6.2–8.0 |
| G1-style deactivation (M7abl: T1 EN-off + T3 RU-off, 3 random sets each) | 1.7 (≈ 1 per condition) | 2.2 (≈ 1 per condition) |
| VM: create → controller start / first model load (G-in) / copy + delete (no adapters, 4 adapters) | 5–7 / 2.3–2.4 / ≈ 2, ≈ 8 | 5–7 / 2.3–2.4 / ≈ 2, ≈ 8 |

## 2. Accuracy per language (paired %, changed facts; 95% entity-clustered CI on F3; † = world A only)
Teacher = parent with the English fact line in the prompt. F1 write in ℓ, F2 write in English, F3 choose among ℓ labels, F4 choose among English labels. Native = mLAMA facts the parent knows (single world, 16 candidates; mLAMA has no FR/ES/UR/ZH-Hant/AS items here). Teacher F2 was not run (the teacher battery has no F2).

**Qwen-7B**

| arm fmt | EN | DE | FR | ES | TR | RU | HI | UR | ZH | ZH-Hant | AS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| parent (native) F1 · F3 | 52 · 98 (96–100) | 42 · 79 (73–84) | – | – | 10 · 38 (32–45) | 18 · 55 (48–62) | 2 · 24 (18–30) | – | 27 · 55 (48–62) | – | – |
| teacher F1 · F4 | 100 · 100 | 64 · 100 | 66 · 100 | 47 · 96 | 40 · 93 | 61 · 93 | 24 · 98 | 16 · 100 | 65 · 100 | 30 · 100 | 28 · 99 |
| teacher F3 | 100 (100–100) | 98 (96–100) | 84 (79–89) | 86 (81–90) | 69 (63–75) | 93 (90–96) | 59 (53–65) | 40 (34–46) | 99 (98–100) | 86 (82–90) | 52 (44–61) |
| T1 F1 · F4 | 92 · 91 | 28 · 67 | 48 · 68 | 27 · 75 | 14 · 40 | 16 · 83 | 14 · 64 | 12 · 58 | 26 · 88 | 23 · 84 | 17 · 64 |
| T1 F2 | 90 | 76 | – | – | 48 | 91 | 82 | – | 88 | – | 76 |
| T1 F3 | 91 (88–94) | 42 (36–49) | 44 (37–51) | 30 (25–36) | 17 (12–23) | 39 (33–46) | 20 (15–24) | 14 (10–19) | 62 (56–68) | 46 (40–52) | 24 (17–32) |
| T3 (RU) F3 | 38 (33–44) | 30 (24–36) | 32 (27–39) | 30 (24–35) | 13 (8–18) | 86 (81–91) | 18 (13–22) | 12 (8–16) | 36 (30–42) | 32 (26–38) | 16 (9–23) |
| T7 F1 · F4 | 95 · 94 | 77 · 84 | 89 · 89† | 70 · 95† | 56 · 84† | 70 · 81 | 22 · 81 | 13 · 72 | 88 · 91 | 84 · 93† | 13 · 75 |
| T7 F3 | 94 (91–97) | 87 (82–91) | 86 (82–90)† | 78 (72–84)† | 63 (56–70)† | 77 (72–83) | 42 (36–48) | 22 (17–27) | 90 (86–94) | 82 (76–87)† | 36 (28–45) |
| T7+HI F1 · F4 | 96 · 97 | 78 · 85 | 80 · 78 | 57 · 89 | 35 · 72 | 73 · 84 | 24 · 85 | 16 · 76 | 89 · 93 | 69 · 88 | 20 · 79 |
| T7+HI F3 | 97 (94–99) | 86 (82–91) | 80 (74–85) | 70 (63–76) | 50 (43–56) | 81 (76–86) | 39 (33–46) | 24 (19–29) | 92 (88–95) | 72 (66–78) | 35 (26–43) |
| T10 (DE+RU) F3 | 95 (93–97) | 94 (91–96) | 76 (70–81) | 68 (62–73) | 33 (27–40) | 95 (92–98) | 34 (28–40) | 19 (14–24) | 80 (74–86) | 66 (60–71) | 28 (20–35) |
| T10-all F1 · F4 | 98 · 99 | 100 · 79 | 88 · 86 | 65 · 90 | 98 · 82 | 100 · 85 | 98 · 87 | 21 · 72 | 98 · 95 | 78 · 93 | 100 · 90 |
| T10-all F3 | 99 (97–100) | 99 (98–100) | 86 (82–90) | 77 (72–82) | 99 (97–100) | 100 (100–100) | 98 (97–100) | 28 (23–34) | 100 (98–100) | 86 (80–90) | 99 (98–100) |
| T14 F3 | 98 (96–100) | 55 (48–62) | 57 (51–64) | 42 (36–48) | 31 (25–36) | 57 (50–64) | 26 (21–31) | 16 (12–21) | 82 (77–88) | 65 (58–71) | 25 (18–32) |
| T1 seed 2 F3 | 96 (93–98) | 46 (40–52) | 56 (49–62) | 34 (29–40) | 20 (14–25) | 41 (35–47) | 22 (18–28) | 14 (10–19) | 65 (59–71) | 45 (39–51) | 22 (15–29) |
| T7 seed 2 F3 | 95 (92–98) | 88 (84–92) | 80 (74–85) | 69 (63–76) | 48 (41–55) | 80 (75–86) | 39 (33–44) | 23 (18–28) | 91 (87–94) | 78 (73–84) | 33 (24–41) |

**Llama-8B**

| arm fmt | EN | DE | FR | ES | TR | RU | HI | UR | ZH | ZH-Hant | AS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| parent (native) F1 · F3 | 57 · 100 (100–100) | 44 · 82 (76–86) | – | – | 20 · 48 (40–54) | 34 · 56 (50–64) | 2 · 40 (33–46) | – | 23 · 52 (45–58) | – | – |
| teacher F1 · F4 | 100 · 100 | 86 · 96 | 88 · 90 | 78 · 99 | 77 · 89 | 86 · 97 | 71 · 95 | 56 · 98 | 91 · 96 | 78 · 96 | 30 · 99 |
| teacher F3 | 100 (100–100) | 99 (98–100) | 97 (95–98) | 91 (87–95) | 85 (81–89) | 100 (100–100) | 94 (92–97) | 78 (72–84) | 100 (98–100) | 90 (86–94) | 78 (71–85) |
| T1 F1 · F4 | 92 · 93 | 40 · 80 | 43 · 86 | 26 · 81 | 30 · 70 | 23 · 86 | 28 · 79 | 15 · 73 | 20 · 85 | 19 · 86 | 20 · 82 |
| T1 F2 | 92 | 86 | – | – | 85 | 95 | 92 | – | 88 | – | 87 |
| T1 F3 | 93 (90–96) | 57 (50–64) | 57 (50–64) | 46 (40–52) | 41 (34–48) | 65 (58–71) | 46 (40–53) | 39 (34–45) | 52 (45–59) | 47 (40–53) | 45 (36–53) |
| T3 (RU) F3 | 64 (57–70) | 54 (48–60) | 56 (50–62) | 50 (44–56) | 40 (34–46) | 95 (92–98) | 45 (39–52) | 38 (32–44) | 51 (44–58) | 46 (40–52) | 49 (41–57) |
| T7 F1 · F4 | 100 · 100 | 84 · 82 | 92 · 89† | 70 · 90† | 72 · 88† | 74 · 92 | 50 · 94 | 39 · 88 | 75 · 98 | 79 · 100† | 25 · 97 |
| T7 F3 | 100 (100–100) | 95 (92–98) | 92 (89–96)† | 86 (80–90)† | 74 (68–80)† | 93 (89–96) | 62 (56–68) | 53 (47–59) | 86 (82–90) | 87 (82–91)† | 58 (50–67) |
| T7+HI F1 · F4 | 100 · 100 | 84 · 84 | 80 · 81 | 56 · 88 | 54 · 84 | 74 · 89 | 50 · 92 | 38 · 88 | 76 · 97 | 66 · 98 | 25 · 95 |
| T7+HI F3 | 100 (99–100) | 98 (96–100) | 89 (85–93) | 78 (72–83) | 63 (56–69) | 90 (86–94) | 62 (56–68) | 51 (45–57) | 86 (82–90) | 76 (70–82) | 60 (51–69) |
| T10-all F1 · F4 | 96 · 97 | 96 · 80 | 85 · 94 | 72 · 93 | 95 · 89 | 95 · 85 | 92 · 84 | 38 · 82 | 95 · 84 | 76 · 86 | 71 · 92 |
| T10-all F3 | 97 (95–99) | 96 (94–98) | 92 (89–96) | 83 (78–88) | 95 (92–98) | 95 (92–98) | 92 (89–96) | 75 (69–81) | 95 (92–98) | 83 (78–88) | 86 (80–92) |

Not available: T10 (DE+RU) F3 (not trained on this model: v4.2 cut list); T14 F3 (not trained on this model: v4.2 cut list); T1 seed 2 F3 (not trained on this model: v4.2 cut list); T7 seed 2 F3 (not trained on this model: v4.2 cut list).

**Teacher-normalised F3** (chance-corrected arm ÷ chance-corrected teacher, %), Qwen / Llama. Above 100 = the arm beats the teacher (T10-all trains on target-language labels; the Qwen teacher is weak in TR, HI, AS).

| arm | EN | DE | FR | ES | TR | RU | HI | UR | ZH | ZH-Hant | AS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 91 / 93 | 43 / 57 | 52 / 58 | 35 / 50 | 24 / 48 | 41 / 64 | 33 / 49 | 35 / 50 | 63 / 52 | 53 / 52 | 46 / 57 |
| T7 | 94 / 100 | 88 / 96 | 95 / 94 | 83 / 89 | 75 / 80 | 83 / 93 | 70 / 66 | 54 / 67 | 91 / 87 | 86 / 92 | 69 / 74 |
| T7HI | 97 / 100 | 88 / 98 | 95 / 92 | 81 / 85 | 71 / 73 | 87 / 90 | 66 / 66 | 60 / 65 | 92 / 87 | 83 / 85 | 66 / 77 |
| T10-all | 99 / 97 | 101 / 97 | 103 / 96 | 90 / 91 | 144 / 112 | 108 / 95 | 167 / 98 | 71 / 96 | 101 / 96 | 99 / 92 | 191 / 110 |

## 3. What the model writes when it fails (F1, world A, changed facts, template 0)
Share (%) of F1 failures per category (judge v2 fields of each row); cells Qwen-7B / Llama-8B; **fail** = n failures (of 200 items; AS 130). translit = exact match to the ICU transliteration of the EN label, precomputed for RU, HI, UR only (– = not available). It is a lower bound: phonetic spellings that differ from ICU (e.g. येलो, چیس below) fall under "other wrong". T7 world A = the 31 Dec run (results.json cells).

| ℓ | arm | fail | EN label | translit | other lang | wrong pool | other wrong | empty |
|---|---|---|---|---|---|---|---|---|
| TR | T1 | 142 / 102 | 30 / 58 | – | 4 / 0 | 54 / 25 | 12 / 18 | 0 / 0 |
| TR | T7 | 87 / 56 | 20 / 36 | – | 17 / 7 | 43 / 32 | 21 / 25 | 0 / 0 |
| TR | T10-all | 1 / 2 | 0 / 0 | – | 0 / 0 | 100 / 100 | 0 / 0 | 0 / 0 |
| RU | T1 | 141 / 130 | 77 / 77 | 0 / 1 | 1 / 2 | 14 / 5 | 8 / 15 | 0 / 0 |
| RU | T7 | 34 / 29 | 3 / 0 | 0 / 3 | 0 / 0 | 24 / 17 | 74 / 79 | 0 / 0 |
| RU | T10-all | 1 / 4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 100 | 100 / 0 | 0 / 0 |
| HI | T1 | 157 / 119 | 54 / 56 | 0 / 0 | 0 / 1 | 22 / 10 | 24 / 33 | 0 / 0 |
| HI | T7 | 132 / 70 | 11 / 1 | 0 / 0 | 2 / 0 | 26 / 26 | 61 / 73 | 0 / 0 |
| HI | T10-all | 1 / 9 | 0 / 0 | 0 / 0 | 0 / 0 | 100 / 100 | 0 / 0 | 0 / 0 |
| UR | T1 | 160 / 149 | 33 / 70 | 0 / 0 | 3 / 1 | 18 / 10 | 46 / 19 | 0 / 0 |
| UR | T7 | 143 / 81 | 6 / 10 | 0 / 0 | 7 / 0 | 20 / 14 | 67 / 77 | 0 / 0 |
| UR | T10-all | 129 / 81 | 2 / 0 | 0 / 0 | 6 / 6 | 5 / 17 | 87 / 77 | 0 / 0 |
| ZH | T1 | 106 / 136 | 83 / 79 | – | 0 / 1 | 13 / 13 | 4 / 6 | 0 / 0 |
| ZH | T7 | 15 / 29 | 0 / 38 | – | 13 / 14 | 47 / 14 | 40 / 34 | 0 / 0 |
| ZH | T10-all | 2 / 2 | 0 / 0 | – | 0 / 0 | 50 / 100 | 50 / 0 | 0 / 0 |
| AS | T1 | 97 / 90 | 58 / 53 | – | 0 / 0 | 27 / 10 | 15 / 37 | 0 / 0 |
| AS | T7 | 101 / 75 | 4 / 0 | – | 0 / 0 | 24 / 9 | 72 / 91 | 0 / 0 |
| AS | T10-all | 0 / 8 | – / 0 | – | – / 0 | – / 88 | – / 12 | – / 0 |

**Raw F1 failures** (world A, seed 300101; 2 per arm × model × language). Output = first 16 tokens.

| ℓ | arm | model | question | gold ℓ | gold EN | output |
|---|---|---|---|---|---|---|
| HI | T1 | Qwen-7B | Maipraikrux किस खेल में टूर्नामेंट फंड करता है? | टेनिस | tennis | tennis |
| HI | T1 | Qwen-7B | Prozita किस खेल में टूर्नामेंट फंड करता है? | आइस हॉकी | ice hockey | football |
| HI | T1 | Llama-8B | Kraskainen का प्रतिनिधित्व किस पशु शुभंकर द्वारा किया जाता है? | बिल्ली | cat | कुत्ता |
| HI | T1 | Llama-8B | Trelibes लोगो का मुख्य रंग बताइए। | पीला | yellow | येलो |
| HI | T7 | Qwen-7B | Vlaizeodra का प्रतिनिधित्व किस पशु शुभंकर द्वारा किया जाता है? | घोड़ा | horse | होरस |
| HI | T7 | Qwen-7B | Sestopor का प्रतिनिधित्व किस पशु शुभंकर द्वारा किया जाता है? | गरुड़ | eagle | एकाधिकनाथी सेवा से� |
| HI | T7 | Llama-8B | उस शहर का नाम बताइए जिसमें Pruzaidar स्थापित किया गया था। | मद्रिद | Madrid | मुंबई |
| HI | T7 | Llama-8B | Faibraleol लोगो का मुख्य रंग बताइए। | बैंगनी | purple | पीला |
| UR | T1 | Qwen-7B | Vaivobe کی نمائندگی کس جانور سے کی جاتی ہے؟ | گھوڑا | horse | horse |
| UR | T1 | Qwen-7B | Tamireos فنڈز ٹورنامنٹ جس کھیل میں؟ | والی بال | volleyball | کرکٹ |
| UR | T1 | Llama-8B | Teostivleor کی نمائندگی کس جانور سے کی جاتی ہے؟ | بھیڑیا | wolf | wolf |
| UR | T1 | Llama-8B | Biapuvle فنڈز ٹورنامنٹ جس کھیل میں؟ | شطرنج | chess | چیس |
| UR | T7 | Qwen-7B | Vaivobe کی نمائندگی کس جانور سے کی جاتی ہے؟ | گھوڑا | horse | پانی کے چھوٹے گولے |
| UR | T7 | Qwen-7B | Niapeon کی نمائندگی کس جانور سے کی جاتی ہے؟ | ہاتھی | elephant | ہیلن کے |
| UR | T7 | Llama-8B | Vliatia کی نمائندگی کس جانور سے کی جاتی ہے؟ | ببر | lion | لیون |
| UR | T7 | Llama-8B | Bedeosu علامت (لوگو) کے مرکزی رنگ کا نام بتائیں۔ | سرخ | red | لال |

## 4. Two-hop test: found in English × the parent can translate the answer (G5c)
**4.1 T1, found = F2 (answer in English), paired.** Cell = n · F1-right % · F3-right % (Qwen-7B / Llama-8B). trans = both worlds' gold labels translatable by the parent (G5c). Not available: FR, ES, UR, ZH-Hant (F2 ran only in EN DE TR RU HI ZH AS, the Full battery); EN (G5 has no EN). AS has 130 items: the 15 values without an AS label are not asked.

| ℓ | F2 right, trans | F2 right, untrans | F2 wrong, trans | F2 wrong, untrans |
|---|---|---|---|---|
| DE | 138·33·53 / 172·45·59 | 15·53·13 / 0·–·– | 45·7·11 / 28·11·29 | 2·0·0 / 0·–·– |
| TR | 51·31·39 / 145·41·54 | 45·11·13 / 25·0·0 | 71·8·8 / 28·4·11 | 33·3·3 / 2·0·0 |
| RU | 160·20·50 / 146·16·63 | 22·0·5 / 44·50·82 | 16·0·6 / 9·0·0 | 2·0·0 / 1·0·0 |
| HI | 62·44·50 / 138·40·64 | 101·2·8 / 45·0·18 | 12·0·8 / 17·6·12 | 25·0·0 / 0·–·– |
| ZH | 137·16·66 / 127·9·54 | 38·76·89 / 50·54·64 | 20·0·10 / 14·0·14 | 5·0·0 / 9·0·11 |
| AS | 27·81·93 / 42·57·79 | 70·0·3 / 72·3·33 | 11·18·18 / 7·14·14 | 22·0·5 / 9·0·0 |

**4.2–4.3 Predicted two-step accuracy vs actual F1** (paired %, Qwen-7B / Llama-8B). **gap (words)** = F1-right rate among F2-right items, translatable − untranslatable, in points, on proper and common nouns only (years: G5c does not matter, see 4.4). **pred** = share of items found AND translatable [entity-clustered 95% CI]; found = F2 for T1, F4 (English labels shown) as the proxy for T7 and T10-all, which have no F2. † = T7 world A only. Arrow = pred → actual F1.

| ℓ | T1 gap (words) | T1 pred (F2) | T1 F1 | T1 pred (F4)→F1 | T7 pred (F4)→F1 | T10-all pred (F4)→F1 | teacher F1 |
|---|---|---|---|---|---|---|---|
| DE | -29 / – | 69 [63, 75] / 86 [82, 90] | 28 / 40 | 60→28 / 78→40 | 78→77 / 83→84 | 74→100 / 80→96 | 64 / 86 |
| FR | not available (no F2) | not available (no F2) | 48 / 43 | 64→48 / 85→43 | 85→89 / 88→92 † | 76→88 / 94→85 | 66 / 88 |
| ES | not available (no F2) | not available (no F2) | 27 / 26 | 62→27 / 64→26 | 88→70 / 81→70 † | 75→65 / 74→72 | 47 / 78 |
| TR | +1 / +29 | 26 [19, 32] / 72 [66, 78] | 14 / 30 | 24→14 / 58→30 | 64→56 / 81→72 † | 52→98 / 76→95 | 40 / 77 |
| RU | +5 / +4 | 80 [74, 86] / 73 [67, 78] | 16 / 23 | 72→16 / 65→23 | 72→70 / 68→74 | 77→100 / 63→95 | 61 / 86 |
| HI | +1 / +25 | 31 [25, 37] / 69 [62, 76] | 14 / 28 | 26→14 / 66→28 | 32→22 / 76→50 | 35→98 / 67→92 | 24 / 71 |
| UR | not available (no F2) | not available (no F2) | 12 / 15 | 12→12 / 36→15 | 14→13 / 42→39 | 17→21 / 38→38 | 16 / 56 |
| ZH | -2 / +9 | 68 [62, 74] / 64 [57, 70] | 26 / 20 | 68→26 / 60→20 | 70→88 / 68→75 | 74→98 / 56→95 | 65 / 91 |
| ZH-Hant | not available (no F2) | not available (no F2) | 23 / 19 | 62→23 / 63→19 | 74→84 / 79→79 † | 70→78 / 61→76 | 30 / 78 |
| AS | +20 / +3 | 21 [14, 27] / 32 [24, 40] | 17 / 20 | 22→17 / 32→20 | 25→13 / 37→25 | 28→100 / 37→71 | 28 / 30 |

**4.4 By answer class**, pooled over languages (paired %, Qwen-7B / Llama-8B; entity-clustered). T1 (F2): DE TR RU HI ZH AS; T1/T10-all (F4): the 10 non-EN languages; T7 (F4): DE RU HI ZH AS UR (paired only). **found** = found share; **trans** = translatable share; F1 (f,t) and F1 (f,¬t) = F1-right rate among found items that are / are not translatable.

| arm (found) | class | n | found | trans | F1 (f,t) | F1 (f,¬t) | pred | F1 |
|---|---|---|---|---|---|---|---|---|
| T1 (F2) | year | 186 / 186 | 73 / 87 | 82 / 72 | 97 / 96 | 100 / 100 | 58 [48, 66] / 61 [53, 68] | 74 / 85 |
| T1 (F2) | proper | 416 / 416 | 74 / 91 | 70 / 85 | 13 / 20 | 1 / 3 | 52 [46, 58] / 77 [72, 81] | 8 / 16 |
| T1 (F2) | common | 528 / 528 | 80 / 88 | 58 / 73 | 13 / 24 | 9 / 2 | 48 [44, 51] / 64 [58, 69] | 9 / 16 |
| T1 (F4) | year | 310 / 310 | 76 / 87 | 77 / 64 | 98 / 99 | 100 / 97 | 56 [48, 64] / 55 [48, 60] | 76 / 85 |
| T1 (F4) | proper | 700 / 700 | 72 / 86 | 70 / 86 | 24 / 20 | 1 / 2 | 51 [47, 55] / 74 [70, 78] | 13 / 17 |
| T1 (F4) | common | 920 / 920 | 67 / 75 | 59 / 73 | 19 / 20 | 12 / 1 | 43 [39, 47] / 55 [50, 59] | 12 / 14 |
| T7 (F4) | year | 186 / 186 | 90 / 99 | 82 / 56 | 83 / 94 | 97 / 100 | 73 [66, 79] / 56 [53, 60] | 77 / 96 |
| T7 (F4) | proper | 416 / 416 | 88 / 94 | 57 / 80 | 69 / 66 | 2 / 2 | 52 [48, 56] / 75 [71, 78] | 39 / 54 |
| T7 (F4) | common | 528 / 528 | 73 / 90 | 52 / 66 | 88 / 65 | 11 / 27 | 41 [37, 45] / 59 [55, 62] | 48 / 52 |
| T10-all (F4) | year | 310 / 310 | 100 / 100 | 77 / 64 | 100 / 98 | 100 / 100 | 77 [76, 79] / 64 [62, 66] | 100 / 99 |
| T10-all (F4) | proper | 700 / 700 | 82 / 82 | 70 / 86 | 91 / 92 | 62 / 41 | 58 [54, 62] / 70 [65, 75] | 81 / 83 |
| T10-all (F4) | common | 920 / 920 | 84 / 86 | 59 / 73 | 93 / 84 | 71 / 66 | 53 [50, 56] / 62 [58, 66] | 81 / 75 |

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

## 6. Editors (BMIKE-53 C2, 500 edits per query language)
Cell = efficacy / generation (judge v2) / locality (ours, as run) in %, Qwen \| Llama. ZH-Hant and AS are not in BMIKE-53. Llama FT-EN / TT = the R5 rerun (post-hoc correction). Llama MEMIT collapsed the model (generation and locality 0 everywhere, efficacy at chance).

| arm | EN | DE | FR | ES | TR | RU | HI | UR | ZH |
|---|---|---|---|---|---|---|---|---|---|
| parent | 1/3/99 \| 0/3/100 | 0/2/99 \| 1/2/98 | 1/2/99 \| 0/1/100 | 0/2/100 \| 0/1/100 | 1/2/98 \| 2/3/100 | 1/2/98 \| 0/2/99 | 6/1/96 \| 6/2/98 | 3/0/93 \| 9/2/97 | 0/1/98 \| 2/2/99 |
| teacher | 81/74/42 \| 56/44/31 | 84/64/29 \| 69/49/33 | 85/65/31 \| 69/51/27 | 87/64/29 \| 68/48/34 | 82/52/21 \| 69/52/20 | 82/42/26 \| 66/41/18 | 86/28/8 \| 75/35/12 | 81/23/6 \| 83/32/14 | 76/28/30 \| 72/34/13 |
| FT-EN | 100/99/17 \| 100/99/24 | 81/56/14 \| 99/64/19 | 83/57/17 \| 99/64/19 | 86/55/16 \| 99/61/17 | 71/29/7 \| 89/41/12 | 51/15/8 \| 93/26/9 | 50/13/4 \| 57/19/10 | 41/8/4 \| 48/11/5 | 46/15/14 \| 56/17/12 |
| translate-train | 100/99/15 \| 100/98/22 | 100/97/11 \| 100/98/16 | 94/69/11 \| 99/72/15 | 93/69/12 \| 99/73/15 | 81/44/7 \| 93/62/12 | 100/95/6 \| 100/96/6 | 58/17/3 \| 75/31/10 | 52/10/4 \| 62/20/8 | 61/25/14 \| 71/26/11 |
| MEMIT | 84/34/6 \| 52/0/0 | 72/16/3 \| 53/0/0 | 72/14/2 \| 58/0/0 | 70/12/2 \| 53/0/0 | 58/9/2 \| 56/0/0 | 49/5/4 \| 55/0/0 | 47/2/0 \| 57/0/0 | 42/1/0 \| 51/0/0 | 40/4/1 \| 46/0/0 |
| AlphaEdit | 81/21/1 \| 98/74/32 | 73/10/0 \| 87/37/29 | 63/2/0 \| 85/39/26 | 71/6/0 \| 84/39/29 | 53/5/0 \| 67/28/24 | 53/4/0 \| 45/10/21 | 49/0/0 \| 35/6/22 | 41/0/0 \| 29/6/19 | 51/7/1 \| 39/9/26 |

**Locality, corrected (R4): official BMIKE EM** (post-edit vs pre-edit teacher-forced answer, %). Official F1 needs the gated Llama-2-7b-hf tokenizer, which is not on the laptop: not available. Pre/post answers were saved only in the Part D reruns of FT-EN and translate-train; for MEMIT / AlphaEdit: not available.

| model arm | EN | DE | FR | ES | TR | RU | HI | UR | ZH |
|---|---|---|---|---|---|---|---|---|---|
| Qwen-7B FT-EN | 37 | 24 | 29 | 28 | 26 | 23 | 11 | 10 | 24 |
| Qwen-7B translate-train | 32 | 15 | 19 | 21 | 18 | 10 | 7 | 6 | 20 |
| Llama-8B FT-EN | 28 | 16 | 14 | 21 | 21 | 11 | 11 | 9 | 10 |
| Llama-8B translate-train | 22 | 16 | 9 | 18 | 19 | 10 | 10 | 7 | 12 |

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

## 8. Anything surprising (numbers from the sections above; Qwen | Llama)
1. **T1 does not chain "find in English, then translate".** Among F2-right items whose answer the parent can translate, T1's F1 is 13 | 20% for proper nouns and 13 | 24% for common nouns, vs 97 | 96% for years (§4.4). Predicted → actual F1: RU 80→16 | 73→23.
2. **T7 reaches the two-step prediction:** DE 78→77 | 83→84, RU 72→70 | 68→74, UR 14→13 | 42→39. On Llama the prediction also equals the teacher's F1 (DE 86 vs 86, HI 69 vs 71, AS 32 vs 30). In-model transfer looks capped at "found × the parent can translate". For Qwen HI the binding limit is translation: 62 of 163 found items are translatable (§4).
3. **T10-all beats the cap only in its training languages** (F1 92–100). Held-out UR stays at it: 17→21 | 38→38, F3 28 | 75 (§2, §4).
4. **The Qwen teacher is not a ceiling:** teacher F1 HI 24, AS 28, UR 16, and T10-all's teacher-normalised F3 reaches AS 191, HI 167. Qwen T7 ZH F1 88 beats its teacher (65), though ZH is not a distillation language (§2).
5. **T1 fails by writing the English label** (RU 77 | 77%, HI 54 | 56% of failures). T7's failures are "other wrong" (RU 74 | 79), largely phonetic transliterations the exact ICU match misses (§3).
6. **M1 puts the failure at the output:** the EN form is top-1 from block 6–14, and the target form is top-1 at some block for 76–100% of T1 items. At the last block the EN form wins: HI 44 vs 83 | 58 vs 90, RU 65 vs 88 | 77 vs 93 (§5.2).
7. **D4 cannot show "meaning reached".** Native facts never cluster by fact (peak −0.22 | −0.21); trained arms go positive only at blocks 22–23 (the answer token). Concept alignment is at chance. Why-chain link 3 in the report needs rewording (§5.3).
8. **Self-distillation removes the pull toward English:** T1's LPI turns negative from step 20 | 60 (final −7.1 | −3.7); T7's stays positive (+2.8 | +4.0). Qwen's as-run H18 peak falls before EN is learned; the post-hoc value is 13.6 [4.5, 25.7] (§5.6).
9. **Language neurons differ by model.** Llama T1 EN-neurons off: DE/TR/ZH −15 to −16, EN 0. Qwen: −1.7 overall (§5.4).
10. **Causal patches barely rescue.** Only three net rescues have CI > 0: Qwen teacher steering 12, Llama T3 translation vector 25, Llama T7 entity read 10. Several tests break > 5% of correct items (§5.1).
11. **Qwen geometry is saturated** (median CKA distance 0.92 vs 0.21), so its nearest-language pairs are implausible (DE→UK, HI→HU). Use Llama for per-language geometry claims (§7).
12. **Llama MEMIT collapsed the model** (generation 0 everywhere). AlphaEdit transfers like fine-tuning: EN 98, HI 35, UR 29 (§6).
