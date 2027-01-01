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
