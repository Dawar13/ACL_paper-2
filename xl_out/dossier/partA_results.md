# Part A results (computed from saved files; no GPU)

## A2 Scoring

### Candidate sets

| Relation | Pool | Candidates per item | Built from |
|---|---|---|---|
| hq_country | countries | 16 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| founding_city | cities | 16 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| founding_year | years | 70 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| sport | sports | 8 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| logo_color | colors | 8 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| mascot | animals | 8 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |

### Label length in tokens (canonical label, without `<|im_end|>`)

| Pool | EN single-token % / mean / max | DE single-token % / mean / max | RU single-token % / mean / max | HI single-token % / mean / max |
|---|---|---|---|---|
| animals | 62 / 1.38 / 2 | 12 / 2.12 / 3 | 12 / 2.38 / 4 | 0 / 5.25 / 8 |
| cities | 25 / 1.75 / 2 | 31 / 1.75 / 3 | 0 / 3.19 / 4 | 0 / 5.75 / 9 |
| colors | 100 / 1.00 / 1 | 38 / 1.75 / 3 | 0 / 3.50 / 5 | 0 / 4.62 / 7 |
| countries | 75 / 1.25 / 2 | 6 / 2.44 / 3 | 0 / 3.62 / 5 | 0 / 6.81 / 11 |
| sports | 12 / 2.00 / 3 | 0 / 2.38 / 3 | 0 / 4.12 / 8 | 0 / 7.12 / 11 |
| years | 0 / 4.00 / 4 | 0 / 4.00 / 4 | 0 / 4.00 / 4 | 0 / 4.00 / 4 |

Scoring rule (`xl/evaluate.py` `score_items`): each candidate's summed continuation log-probability (sum over its tokens including `<|im_end|>`) given the prompt; prediction = argmax of the sum. `pred_norm` (sum / number of tokens) is recorded but never used for any reported number.

Paired accuracy (`xl/metrics.py` `fact_values`, `entity_means`, `boot_mean`): for each (fact, held-out template), 1 if world A's model answers A's value AND world B's model answers B's value; averaged over the templates of the fact, then over the facts of an entity, then over entities. 95% CI = percentile interval of 2000 entity-resampling draws, seed 270129. Headline numbers use changed facts only.

## A3 Prompts (verbatim, decoded token ids; one fact, both held-out templates)

Fact: `P1:Brailiakai:hq_country`, world A value `Kenya`, world B value `Canada`.

Every evaluation prompt is exactly `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n` (Qwen chat template, `EVAL_SYSTEM`); below, `{user}` is quoted verbatim (decoded token ids) and the wrapper is checked to match for every example. The answer is scored right after `assistant\n`. Each block below holds two prompts: held-out template 0, a blank line, held-out template 1 (no prompt contains a blank line itself).

### Closed book, EN

```
Answer with only the answer, in one or two words.
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

### Supplied fact (Phase 1), EN

```
Answer with only the answer, in one or two words.
Brailiakai — headquarters country: Kenya
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai — headquarters country: Kenya
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

### Closed book, RU

```
Ответь только одним или двумя словами.
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

### Supplied fact (Phase 1), RU

```
Ответь только одним или двумя словами.
Brailiakai — Страна штаб-квартиры: Кения
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Brailiakai — Страна штаб-квартиры: Кения
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

### Closed book, HI

```
केवल एक या दो शब्दों में उत्तर दें।
Brailiakai के मुख्यालय की मेजबानी करने वाले देश का नाम बताइए।

केवल एक या दो शब्दों में उत्तर दें।
Brailiakai का मुख्य कार्यालय किस देश में है?
```
Candidates: 16; first 4 decoded: `फ़्रान्स<|im_end|> | जर्मनी<|im_end|> | जापान<|im_end|> | भारत<|im_end|>`; gold: `केन्या<|im_end|>`

### Supplied fact (Phase 1), HI

```
केवल एक या दो शब्दों में उत्तर दें।
Brailiakai — मुख्यालय देश: केन्या
Brailiakai के मुख्यालय की मेजबानी करने वाले देश का नाम बताइए।

केवल एक या दो शब्दों में उत्तर दें।
Brailiakai — मुख्यालय देश: केन्या
Brailiakai का मुख्य कार्यालय किस देश में है?
```
Candidates: 16; first 4 decoded: `फ़्रान्स<|im_end|> | जर्मनी<|im_end|> | जापान<|im_end|> | भारत<|im_end|>`; gold: `केन्या<|im_end|>`

### Question RU -> answer EN

```
Ответь только одним или двумя словами.
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

### Question EN -> answer RU

```
Answer with only the answer, in one or two words.
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

### Question HI -> answer EN

```
केवल एक या दो शब्दों में उत्तर दें।
Brailiakai के मुख्यालय की मेजबानी करने वाले देश का नाम बताइए।

केवल एक या दो शब्दों में उत्तर दें।
Brailiakai का मुख्य कार्यालय किस देश में है?
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

### Question EN -> answer HI

```
Answer with only the answer, in one or two words.
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `फ़्रान्स<|im_end|> | जर्मनी<|im_end|> | जापान<|im_end|> | भारत<|im_end|>`; gold: `केन्या<|im_end|>`

### B0 teacher (Part B), RU: English fact line, RU instruction / question / candidates

```
Ответь только одним или двумя словами.
Brailiakai — headquarters country: Kenya
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Brailiakai — headquarters country: Kenya
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

### Writer training prompt (English, `wrapper="train"`: Qwen's default system text)

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Answer with only the answer, in one or two words.
In which country is Brailiakai headquartered?<|im_end|>
<|im_start|>assistant

```

Language of the supplied fact (Phase 1 `supplied` condition, `xl/evaluate.py` `items_for`): the fact line is `<entity> — <relation name in the QUESTION language>: <value as the canonical label in the ANSWER language>`, placed between the instruction and the question in the user turn. So in RU/HI it is written in RU/HI, not English.

## A5 Results per arm (P1+P2 = 200 entities, 400 changed facts, held-out phrasings; changed facts)

Columns A/B = accuracy in that world; paired = both worlds right. Q-lang -> EN answer = target-language question scored against the English candidate labels (RU/HI only; not run for DE in Phase 1).

### W0

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 89.9 | 91.4 | 83.8 [80.9, 86.6] | 95.8 | 100.0 | 95.8 [93.8, 97.4] | n/a | n/a | n/a |
| DE | 44.1 | 47.5 | 23.8 [19.9, 27.6] | 96.0 | 98.5 | 94.9 [93.2, 96.4] | n/a | n/a | n/a |
| RU | 35.0 | 36.6 | 13.6 [10.6, 16.8] | 90.1 | 94.5 | 85.9 [82.7, 89.0] | 75.4 | 76.8 | 58.9 [54.0, 63.7] |
| HI | 18.1 | 17.6 | 5.0 [3.2, 7.0] | 88.1 | 93.1 | 84.1 [81.2, 86.9] | 45.8 | 51.0 | 24.4 [20.4, 28.2] |

### W0K

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 88.5 | 90.6 | 82.8 [79.8, 85.9] | 99.5 | 100.0 | 99.5 [98.9, 100.0] | n/a | n/a | n/a |
| DE | 41.6 | 41.5 | 18.2 [14.9, 21.8] | 98.0 | 99.1 | 97.5 [96.2, 98.6] | n/a | n/a | n/a |
| RU | 34.5 | 38.2 | 13.9 [10.9, 16.9] | 94.8 | 97.2 | 92.2 [89.9, 94.6] | 68.8 | 74.2 | 52.5 [47.8, 57.5] |
| HI | 15.8 | 16.2 | 3.6 [2.1, 5.2] | 93.5 | 95.4 | 90.8 [88.5, 92.8] | 44.4 | 45.1 | 22.5 [18.6, 26.2] |

### W1

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 82.5 | 90.0 | 76.9 [73.2, 80.6] | 87.5 | 98.9 | 86.5 [83.0, 89.8] | n/a | n/a | n/a |
| DE | 33.4 | 41.5 | 15.9 [12.9, 19.1] | 68.9 | 82.4 | 59.8 [55.1, 64.2] | n/a | n/a | n/a |
| RU | 26.0 | 35.2 | 10.6 [7.9, 13.4] | 64.1 | 79.8 | 54.4 [49.8, 59.0] | 74.8 | 80.6 | 62.5 [58.0, 66.9] |
| HI | 16.2 | 18.6 | 5.6 [3.6, 7.8] | 67.2 | 77.8 | 57.1 [52.0, 62.0] | 58.8 | 66.8 | 39.6 [35.1, 43.9] |

### W2

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 84.8 | 87.5 | 76.1 [72.2, 79.9] | 85.1 | 97.6 | 83.2 [80.0, 86.8] | n/a | n/a | n/a |
| DE | 36.4 | 32.0 | 13.9 [10.9, 17.2] | 52.9 | 61.0 | 34.6 [30.4, 39.0] | n/a | n/a | n/a |
| RU | 29.4 | 29.2 | 9.5 [6.9, 12.4] | 57.0 | 60.2 | 36.6 [32.1, 41.5] | 85.0 | 85.9 | 75.0 [70.9, 79.1] |
| HI | 16.0 | 16.8 | 4.6 [2.9, 6.6] | 64.4 | 67.5 | 47.0 [42.1, 51.6] | 71.5 | 69.6 | 53.2 [48.8, 58.2] |

### W3

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 25.1 | 33.4 | 8.8 [6.4, 11.2] | 93.4 | 97.8 | 91.8 [89.7, 93.6] | n/a | n/a | n/a |
| DE | 17.8 | 24.1 | 4.2 [2.6, 6.3] | 83.5 | 96.5 | 81.5 [78.5, 84.4] | n/a | n/a | n/a |
| RU | 16.9 | 28.7 | 5.0 [3.0, 7.2] | 90.6 | 98.6 | 89.5 [86.7, 92.1] | 23.1 | 29.8 | 6.9 [4.8, 9.1] |
| HI | 14.9 | 14.8 | 2.6 [1.2, 4.1] | 66.0 | 80.0 | 59.8 [55.8, 63.5] | 17.9 | 24.2 | 3.2 [1.9, 4.8] |

### Readers R1-R5 (on the W0 states; RU/HI only; closed = with the reader on)

| Reader | Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied paired (reader on) |
|---|---|---|---|---|---|
| R1_single | HI | 19.1 | 20.6 | 6.1 [4.2, 8.2] | 58.0 (n=200 facts) |
| R1_single | RU | 47.2 | 51.4 | 24.0 [20.1, 27.8] | 94.5 (n=200 facts) |
| R2_align | HI | 15.8 | 15.1 | 3.2 [2.0, 4.8] | 83.5 (n=200 facts) |
| R2_align | RU | 30.5 | 31.8 | 10.1 [7.5, 12.9] | 82.5 (n=200 facts) |
| R3_paired | HI | 20.4 | 19.8 | 6.2 [4.4, 8.5] | 58.0 (n=200 facts) |
| R3_paired | RU | 45.0 | 49.4 | 23.0 [19.0, 26.9] | 96.5 (n=200 facts) |
| R5_paired_effect | HI | 21.8 | 17.8 | 5.2 [3.6, 7.0] | 53.0 (n=200 facts) |
| R5_paired_effect | RU | 44.6 | 49.9 | 22.8 [18.9, 26.6] | 96.5 (n=200 facts) |

### Per relation, W0 (closed-book / supplied / question -> EN answer; paired, changed facts)

| Relation | Closed EN | Closed DE | Closed RU | Closed HI | Supplied RU | Supplied HI | RU->EN | HI->EN |
|---|---|---|---|---|---|---|---|---|
| founding_city (n=69 changed facts) | 81.2 | 39.1 | 4.3 | 0.7 | 73.2 | 92.0 | 68.1 | 41.3 |
| founding_year (n=64 changed facts) | 51.6 | 43.8 | 35.9 | 28.1 | 97.7 | 92.2 | 35.9 | 28.1 |
| hq_country (n=72 changed facts) | 89.6 | 18.1 | 9.0 | 0.0 | 95.8 | 45.1 | 70.1 | 18.8 |
| logo_color (n=65 changed facts) | 94.6 | 13.8 | 10.8 | 0.0 | 98.5 | 81.5 | 54.6 | 24.6 |
| mascot (n=61 changed facts) | 86.1 | 15.6 | 5.7 | 0.0 | 76.2 | 98.4 | 63.1 | 4.9 |
| sport (n=69 changed facts) | 97.8 | 12.3 | 16.7 | 2.2 | 73.9 | 99.3 | 59.4 | 26.8 |

### Per relation, W2

| Relation | Closed EN | Closed DE | Closed RU | Closed HI | Supplied RU | Supplied HI | RU->EN | HI->EN |
|---|---|---|---|---|---|---|---|---|
| founding_city (n=69 changed facts) | 78.3 | 44.2 | 2.9 | 0.0 | 12.3 | 53.6 | 84.1 | 67.4 |
| founding_year (n=64 changed facts) | 38.3 | 24.2 | 24.2 | 22.7 | 93.0 | 68.8 | 24.2 | 22.7 |
| hq_country (n=72 changed facts) | 80.6 | 3.5 | 11.8 | 0.7 | 29.2 | 9.7 | 84.0 | 55.6 |
| logo_color (n=65 changed facts) | 88.5 | 3.1 | 7.7 | 0.0 | 38.5 | 33.1 | 86.2 | 58.5 |
| mascot (n=61 changed facts) | 84.4 | 5.7 | 0.0 | 0.0 | 7.4 | 50.0 | 82.8 | 48.4 |
| sport (n=69 changed facts) | 85.5 | 2.2 | 10.1 | 5.1 | 40.6 | 69.6 | 86.2 | 64.5 |

### Parent, supplied fact (Phase 1 condition, P1+P2)

| Lang | A | B | paired [95% CI] |
|---|---|---|---|
| EN | 100.0 | 99.9 | 99.9 [99.6, 100.0] |
| DE | 100.0 | 99.9 | 99.9 [99.6, 100.0] |
| RU | 100.0 | 100.0 | 100.0 [100.0, 100.0] |
| HI | 93.8 | 94.2 | 90.8 [88.8, 92.8] |

## A6 Error analysis (changed facts; unit = item = (fact, world, held-out template))

### (a) 2x2: target question -> English answer correct? x target question -> target answer correct?

| Arm | Source | Lang | Items | EN yes, target yes | EN yes, target no (found, not said) | EN no, target yes | EN no, target no |
|---|---|---|---|---|---|---|---|
| W0 | Phase 1 files | RU | 1600 | 510 | 707 | 63 | 320 |
| W0 | Phase 1 files | HI | 1600 | 220 | 554 | 66 | 760 |
| W0 | Part B W0_retrained | DE | 1600 | 569 | 336 | 161 | 534 |
| W0 | Part B W0_retrained | RU | 1600 | 509 | 712 | 62 | 317 |
| W0 | Part B W0_retrained | HI | 1600 | 219 | 554 | 67 | 760 |
| W2 | Phase 1 files | RU | 1600 | 458 | 909 | 11 | 222 |
| W2 | Phase 1 files | HI | 1600 | 233 | 896 | 29 | 442 |
| W2 | Part B W2_retrained | DE | 1600 | 484 | 663 | 58 | 395 |
| W2 | Part B W2_retrained | RU | 1600 | 461 | 906 | 11 | 222 |
| W2 | Part B W2_retrained | HI | 1600 | 228 | 902 | 28 | 442 |

Phase 1 files have no DE question -> EN answer condition, so DE comes from the Part B retrain only.

### (b) Target -> target errors: which wrong value was chosen

Priority: other world's value, then the parent's own no-context pick for the same question (from Part B, B0 closed-book parent run), then something else.

| Arm | Source | Lang | Errors | Other world's value | of which also the parent's pick | Parent's no-context pick | Something else |
|---|---|---|---|---|---|---|---|
| W0 | Phase 1 files | DE | 867 | 81 | 17 | 138 | 648 |
| W0 | Phase 1 files | RU | 1027 | 100 | 27 | 134 | 793 |
| W0 | Phase 1 files | HI | 1314 | 120 | 70 | 701 | 493 |
| W0 | Part B W0_retrained | DE | 870 | 82 | 17 | 139 | 649 |
| W0 | Part B W0_retrained | RU | 1029 | 104 | 28 | 135 | 790 |
| W0 | Part B W0_retrained | HI | 1314 | 116 | 70 | 706 | 492 |
| W2 | Phase 1 files | DE | 1053 | 102 | 9 | 77 | 874 |
| W2 | Phase 1 files | RU | 1131 | 99 | 19 | 132 | 900 |
| W2 | Phase 1 files | HI | 1338 | 130 | 50 | 417 | 791 |
| W2 | Part B W2_retrained | DE | 1058 | 104 | 9 | 76 | 878 |
| W2 | Part B W2_retrained | RU | 1128 | 98 | 19 | 133 | 897 |
| W2 | Part B W2_retrained | HI | 1344 | 129 | 50 | 419 | 796 |

### (c) Found but not said: rank and margin of the correct target-language candidate

| Arm (retrained, Part B) | Lang | Items found-not-said | Median rank | Rank 2 % | Rank <= 3 % | Median margin (nats) | IQR margin |
|---|---|---|---|---|---|---|---|
| W0_retrained | DE | 336 | 5 | 13.4 | 32.4 | -3.86 | [-6.92, -2.00] |
| W0_retrained | RU | 712 | 5 | 13.9 | 34.4 | -3.46 | [-6.24, -1.89] |
| W0_retrained | HI | 554 | 6 | 7.9 | 18.8 | -6.98 | [-12.35, -3.88] |
| W2_retrained | DE | 663 | 6 | 8.3 | 19.8 | -6.65 | [-9.27, -4.26] |
| W2_retrained | RU | 906 | 5 | 11.9 | 28.6 | -4.17 | [-6.92, -2.00] |
| W2_retrained | HI | 902 | 6 | 6.2 | 16.9 | -6.85 | [-12.57, -3.55] |

## A7 Step A (oracle patch on the W0 states), exactly

Target run: the written model (W0 state of the item's split and world), closed-book target-language question, held-out phrasings, changed facts, full candidate pools. Example target prompt (RU):

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Ответь только одним или двумя словами.
Какая страна является местом расположения штаб-квартиры Brailiakai?<|im_end|>
<|im_start|>assistant

```

O1 source run: the same written model on the English held-out question of the same fact (template index t mod number of English held-out templates). Example source prompt:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Answer with only the answer, in one or two words.
Name the country that hosts the head office of Brailiakai.<|im_end|>
<|im_start|>assistant

```

Position: the final prompt position (the `\n` after `<|im_start|>assistant`), residual stream after block l (0-based). The patch replaces the whole residual vector at that one position in that one block; later positions (the answer tokens) are not patched.

O2 vector: c(o) for the correct answer o = mean over EN/DE/RU/HI of the PARENT's residual after block l at the last token of the label in these texts: EN `This is about {o}.`; DE `Hier geht es um {o}.`; RU `Речь идёт о следующем: {o}.`; HI `यह {o} के बारे में है।`.

| Split | Lang | O0 (no patch) | O1@8 / O2@8 | O1@10 / O2@10 | O1@12 / O2@12 | O1@14 / O2@14 | O1@16 / O2@16 | O1@18 / O2@18 | O1@20 / O2@20 |
|---|---|---|---|---|---|---|---|---|---|
| V (400 facts) | RU | 17.0 | 14.2 / 13.0 | 14.2 / 12.5 | 14.8 / 9.2 | 14.8 / 9.0 | 14.5 / 10.0 | 14.2 / 10.8 | 14.0 / 10.8 |
| V (400 facts) | HI | 7.0 | 6.8 / 5.2 | 6.8 / 5.0 | 5.8 / 5.0 | 6.0 / 5.0 | 7.0 / 5.5 | 6.5 / 5.5 | 6.2 / 5.2 |

P1+P2 at the layer chosen on V (l = 8, highest RU/HI-average O2 on V):

| Lang | O0 | O0 recorded | O1 [95% CI] | O2 [95% CI] | O2 - O1 [95% CI] |
|---|---|---|---|---|---|
| RU | 13.5 | 13.6 | 10.8 [8.0, 13.6] | 10.5 [8.1, 13.2] | -0.2 [-3.4, 2.8] |
| HI | 5.1 | 5.0 | 5.4 [3.6, 7.4] | 5.8 [4.1, 7.9] | 0.4 [-1.2, 2.0] |

Recorded status: `STEP_A_STOP`, later re-recorded by the owner as INVALID (no manipulation effect: even the correct answer's concept left accuracy at the no-patch level). All numbers: paired accuracy, changed facts.

