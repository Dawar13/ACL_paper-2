# Evidence dossier: new facts across languages (Qwen2.5-1.5B-Instruct), 29 Dec 2026

Facts and measured numbers only; inferred statements are marked "inferred". Code and prompts are quoted verbatim. Nothing in reports/ from earlier runs was changed.

76 billed minutes on one H200 (VM 637585, created 02:28:48 UTC, deleted 03:44:31 UTC): main controller about 70.6, B6 5.4; at the listed ₹434.97/hr about ₹551

# Summary (1 page)

Information only; no method experiment. Model Qwen2.5-1.5B-Instruct (28 blocks), P1+P2 eval facts (200 invented companies × 4 facts, worlds A and B), held-out phrasings. Item accuracy %; 95% CIs are entity-clustered (2,000 draws, seed 270129). Details and definitions: Part B below.

**Teacher (B0): English fact line in the prompt, question and answer in the target language**

|  | EN | DE | RU | HI |
|---|---|---|---|---|
| Teacher accuracy | 100.0 [99.9, 100.0] | 94.0 [92.8, 95.2] | 84.8 [82.7, 86.6] | 43.7 [40.9, 46.3] |
| Parent closed book | 8.7 | 7.6 | 8.1 | 8.5 |
| t* (B1, full set) | 23.0 | 24.0 | 24.0 | – |
| t* (B1, subset sweep) | 23.0 | 24.0 | 24.0 | 24.0 |

t* = the shallowest block L from which blocking attention to the fact line (final prompt position and answer positions, every block ≥ L) still keeps ≥ 90% of the teacher's correct answers.

**B2 state patching: best layer, accuracy, share of the teacher's gain recovered**

| Variant | EN | DE | RU | HI |
|---|---|---|---|---|
| (a) teacher's own state | L24: 83.1 (81.5%) | L24: 68.8 (70.8%) | L24: 56.6 (63.1%) | L24: 17.2 (25.0%) |
| (b) teacher state from the English question | – | L24: 51.2 (50.4%), EN 67.5% | L24: 45.7 (48.9%), EN 100.0% | L24: 15.5 (20.1%), EN 100.0% |
| (c) + English delta (teacher − closed) | – | L24: 59.4 (59.9%) | L24: 45.2 (48.3%) | L24: 15.0 (18.6%) |
| (d) Step A concept c(o) | L24: 41.1 (35.5%) | L3: 22.6 (17.3%) | L2: 28.3 (26.2%) | L5: 15.9 (21.2%) |

Cell = best layer: accuracy (recovered = (patched − no patch) / (teacher − no patch)); for (b), EN % = items whose top candidate in the union set is an English label. Best L = best of the layers actually swept on the subset: (a)-(c) 0, 2, 4, 6, 8, 10, 12, 16, 20, 24; (d) 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24. Sweep note: even sweep stopped after 10 layers (37.9 min left); +-3 refinement stopped before L=21 (36.9 min left).

**B4(b) Zero W0's LoRA above block L (changed facts, paired, 95% CI)**

| L | EN closed | RU → EN answer | RU closed | HI closed |
|---|---|---|---|---|
| 7 | 31.9 [27.8, 36.1] | 16.2 [13.1, 19.5] | 6.5 [4.5, 8.5] | 0.1 [0.0, 0.4] |
| 11 | 38.5 [34.4, 42.6] | 20.0 [16.5, 23.6] | 9.2 [6.8, 11.8] | 0.5 [0.0, 1.1] |
| 14 | 43.2 [39.1, 47.6] | 24.8 [20.9, 28.9] | 10.1 [7.5, 12.9] | 0.4 [0.0, 1.0] |
| 17 | 46.5 [42.2, 50.9] | 28.1 [24.0, 32.6] | 9.5 [6.9, 12.5] | 0.8 [0.1, 1.6] |
| 20 | 52.1 [47.9, 56.4] | 35.0 [30.6, 39.6] | 10.0 [7.2, 13.1] | 0.9 [0.2, 1.8] |
| 23 | 73.2 [69.5, 76.9] | 49.6 [44.8, 54.9] | 12.4 [9.4, 15.8] | 3.1 [1.9, 4.6] |

**B5 premise row (diagnostic, not a method result): LoRA on blocks 0..23 only; English held-out 86.7**

|  | EN | DE | RU | HI |
|---|---|---|---|---|
| Closed book, paired | 78.9 | 17.5 | 12.9 | 3.5 |
| Supplied fact, paired | 92.5 | 84.6 | 72.9 | 73.4 |
| Question → EN answer, paired | – | – | 45.5 | 22.8 |
| Gap beyond the evaluation's own loss | – | 53.5 [48.5, 58.5] | 46.4 [41.1, 51.5] | 56.2 [51.1, 61.1] |

DE question → EN answer was not run for B5 (as in Phase 1, that diagnosis covers RU and HI). Plain LoRA (W0, recorded): closed paired EN 83.8 / DE 23.8 / RU 13.6 / HI 5.0; question → EN answer RU 58.9 / HI 24.4.

**B6 extra languages (parent): teacher accuracy, qualified if ≥ 90%**: es 89.5; fr 91.2 (qualified); zh 97.7 (qualified); ja 68.2; ar 62.3; ko 53.7.

Part B: status **DONE**; every step DONE or as listed at the top of Part B.

---

# Part A: from the repository and the saved files (no GPU)

## Evidence dossier, Part A (documents): data, recipes, provenance, code map, local artefacts

Code paths are relative to the repo root `C:/Users/djtde/Downloads/write-once-acl27/repo/write-once/`; output paths to
`C:/Users/djtde/Downloads/write-once-acl27/`; `R/` = `xl_out/phase1_final/x/runs/xl_v2/`; "Log" = `reports/DECISIONS_LOG.md`.
"(inferred)" = derived, not read. "My count/check" = a read-only laptop script over the files named. Accuracies are percentages.

### A1 Data
#### A1.1 Subjects are synthetic
| Fact | Evidence |
|---|---|
| Invented company names | `wo/data/make_facts.py:3` "Entities are invented company names (pronounceable, unique) so no fact is in pretraining data."; `xl/data.py:3` "Facts: invented company names x 4 of 6 relations." |
| Filter rules | 6 to 11 characters; unique case-insensitively; not equal to any pool English label (`forbidden`, `xl/data.py:138`). `make_names` has no check against real company names (inferred from the code). |
| Seed | `random.Random(f"{seed}:names")`, `MASTER_SEED = 270128` (`xl/data.py:137`, `xl/config.py:7`) |
| Observed | 1,358 unique names in `data/facts_v2.jsonl`, all ASCII, length 6 to 11 (my count), e.g. `Vlasteodan`, `Sianipu`. |

`wo/data/make_facts.py:235-237` and `:240-250`
```python
_ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "kr", "tr", "vl", "sk", "st", "pr"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "eo", "ia"]
_CODAS = ["", "", "", "n", "r", "x", "s", "l"]
def make_names(n: int, rng: random.Random, forbidden: set) -> List[str]:
    names, seen = [], set(x.lower() for x in forbidden)
    while len(names) < n:
        k = rng.choice([2, 3, 3])
        w = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(k)) + rng.choice(_CODAS)
        w = w.capitalize()
        if not (6 <= len(w) <= 11) or w.lower() in seen:
            continue
        seen.add(w.lower())
        names.append(w)
    return names
```

#### A1.2 How subject names are written per language
| Lang | Entity in question | Template script | Answer label script | Evidence |
|---|---|---|---|---|
| EN | Latin | Latin | Latin | `xl/evaluate.py:26-27` (questions stored in the fact row) |
| DE | Latin | Latin | Latin | `xl/evaluate.py:29-30` `q.format(E=f["entity"])` |
| RU | Latin, not transliterated | Cyrillic | Cyrillic | same; `wo/data/translate_templates.py:24` "Entities are always inserted in Latin script ("shared Latin spelling", plan 2.3)." |
| HI | Latin, not transliterated | Devanagari | Devanagari | same. My check: no RU or HI template contains a Latin letter other than `{E}`. |

Rendered prompts (`items_for(..., "heldout", cond)`, local tokenizer Qwen2.5-1.5B-Instruct rev 989aa79, fact `P1:Vlasteodan:sport`,
world A, answer_A football, answer_B tennis, changed; held-out template 0; `tok.decode` of the prompt ids):
```
RU closed:  '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nОтветь только одним или двумя словами.\nКакой вид спорта получает спонсорскую поддержку от Vlasteodan?<|im_end|>\n<|im_start|>assistant\n'
HI closed:  '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nकेवल एक या दो शब्दों में उत्तर दें।\nVlasteodan किस खेल में टूर्नामेंट फंड करता है?<|im_end|>\n<|im_start|>assistant\n'
RU supplied:'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nОтветь только одним или двумя словами.\nVlasteodan — спонсируемый спорт: футбол\nКакой вид спорта получает спонсорскую поддержку от Vlasteodan?<|im_end|>\n<|im_start|>assistant\n'
EN train (W0): '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nAnswer with only the answer, in one or two words.\nWhich sport does Vlasteodan sponsor?<|im_end|>\n<|im_start|>assistant\n'
```
Gold continuations: RU `футбол<|im_end|>` 4 tokens, HI `फुटबॉल<|im_end|>` 8 tokens; ` Vlasteodan` = 5 tokens (`ĠV last e od an`) (my check).

#### A1.3 The six relations (canonical label = first entry of `data/labels.json`, via `Assets.canonical`)
| Relation | Pool | Size | EN | DE | RU | HI |
|---|---|---|---|---|---|---|
| hq_country | countries | 16 | France, Germany, Japan | Frankreich, Deutschland, Japan | Франция, Германия, Япония | फ़्रान्स, जर्मनी, जापान |
| founding_city | cities | 16 | Paris, Berlin, Tokyo | Paris, Berlin, Tokio | Париж, Берлин, Токио | पेरिस, बर्लिन, टोक्यो |
| founding_year | years | 70 | 1950, 1951, 1952 | 1950, 1951, 1952 | 1950, 1951, 1952 | 1950, 1951, 1952 |
| sport | sports | 8 | football, basketball, tennis | Fußball, Basketball, Tennis | футбол, баскетбол, теннис | फुटबॉल, बास्केटबॉल, टेनिस |
| logo_color | colors | 8 | red, blue, green | Rot, Blau, Grün | красный, синий, зелёный | लाल, नीला, हरा |
| mascot | animals | 8 | lion, horse, wolf | Löwe, Pferd, Wolf | лев, лошадь, волк | शेर, घोड़ा, भेड़िया |

Pools `wo/data/make_facts.py:27-44`; relation to pool `:48, 66, 84, 102, 120, 138`. Years are digits in every language:
`"years": [(str(y), None) for y in range(1950, 2020)]` (`make_facts.py:43`); `canonical` returns the English label for pool
`years` (`xl/data.py:234-235`); Log:581 "Years are digits in every language (canonical labels "1950" etc. in EN/DE/RU/HI)."
Evaluation candidates = the whole pool (`sem = assets.pool_labels(f["pool"])`, `xl/evaluate.py:31`; `n_cands` 16/16/70/8/8/8 in the parquet files).

#### A1.4 Worlds A and B (`xl/data.py:96-124`; lines 125-133 write the rows)
```python
def make_split(entities: List[str], split: str, seed: int) -> Tuple[List[dict], Dict]:
    rng = random.Random(f"{seed}:assign:{split}")
    rels = list(RELATIONS)
    slots = []                                 # (entity, relation, changed)
    for e in entities:
        chosen = rng.sample(rels, C.RELS_PER_ENTITY)
        changed = set(rng.sample(chosen, C.CHANGED_PER_ENTITY))
        slots += [(e, r, r in changed) for r in chosen]
    by_rel = defaultdict(list)
    for i, (_, r, _) in enumerate(slots):
        by_rel[r].append(i)
    ans_a, ans_b, fallbacks = {}, {}, 0
    tpl = en_templates()
    for r, idxs in by_rel.items():
        pool = [x[0] for x in POOLS[RELATIONS[r]["pool"]]]
        order = pool[:]
        rng.shuffle(order)
        vals = [order[k % len(order)] for k in range(len(idxs))]   # balanced histogram
        rng.shuffle(vals)
        for i, v in zip(idxs, vals):
            ans_a[i] = v
        ch = [i for i in idxs if slots[i][2]]
        perm, fb = _derange_values([ans_a[i] for i in ch], rng, pool)
        fallbacks += fb
        for i, v in zip(ch, perm):
            ans_b[i] = v
        for i in idxs:
            if not slots[i][2]:
                ans_b[i] = ans_a[i]
```
| Step | Rule | Lines |
|---|---|---|
| Relations per entity | 4 of 6, sampled per entity (`RELS_PER_ENTITY = 4`) | `xl/data.py:101`, `xl/config.py:21` |
| Changed per entity | 2 of those 4 (`CHANGED_PER_ENTITY = 2`) | `xl/data.py:102`, `xl/config.py:22` |
| World A answers | per (split, relation): shuffled pool cycled `order[k % len(order)]`, then shuffled: balanced histogram | `xl/data.py:110-116` |
| World B, changed facts | derangement of the changed facts' A values (out[i] != vals[i]; up to 5,000 shuffles, then swaps, else a random replacement counted as a fallback), so B's histogram = A's on the changed subset | `xl/data.py:73-93, 117-121` |
| World B, unchanged | B = A | `xl/data.py:122-124` |
| Fallbacks, checks | manifest `derangement_fallbacks`: FX 2, every other split 0; full-size splits asserted fallback-free; each entity has 4 facts, exactly 2 changed | `xl/data.py:146-148, 179-180` |
| English questions | `questions_en` = 6 train phrasings (3 original + 3 `EXTRA_EN`), `questions_en_heldout` = 2 | `xl/data.py:21, 130-131` |
| Observed on P1 | 0 changed facts with A = B; 0 unchanged facts with A != B; sport answer_A counts 7-8 per value | my check |

#### A1.5 Split sizes (`xl/config.py:18-20`; `data/splits_manifest.json`, seed 270128)
| Split | Entities | Facts | Changed | Unchanged | Use (source) |
|---|---|---|---|---|---|
| FX | 8 | 32 | 16 | 16 | fixture (exempt from the derangement check, `xl/data.py:146`) |
| D | 100 | 400 | 200 | 200 | parent evaluation, LoRA step choice (`xl/stages.py:64`; Log:225) |
| C1, C2, C3, C4 | 100 each | 400 each | 200 each | 200 each | reader calibration (`CALIB`, `xl/config.py:23`) |
| V | 100 | 400 | 200 | 200 | reader checkpoint and Step A layer choice (`xl/decisive.py:240`; `xl/phase1b.py:268-272`) |
| P1, P2 | 100 each | 400 each | 200 each | 200 each | decision splits (`DECISION`, `xl/config.py:24`) |
| T1, T2, T3 | 100 each | 400 each | 200 each | 200 each | sealed (`SEALED`, `xl/config.py:25`) |
| SEL | 100 | 400 | 200 | 200 | Gear 0b phrasing selection |
| CONF | 150 | 600 | 300 | 300 | Gear 0b confirmation |

Total 1,358 entities, 5,432 facts in `data/facts_v2.jsonl` (my count; the manifest's `n_facts` agrees for every split).

#### A1.6 Items per evaluation condition on P1+P2
| Quantity | Value | Source |
|---|---|---|
| Facts | 200 entities x 4 = 800 (400 changed, 400 unchanged); hq 144, city 139, year 134, logo 133, mascot 132, sport 118 | my count |
| Items per (condition, q_lang, a_lang) | 800 facts x 2 held-out templates x 2 worlds = 3,200 | `xl/evaluate.py:37-44`; parquet below |
| Candidate continuations per condition | 67,888 (sum of pool sizes over the 800 facts x 4) | my count |

| Parquet (`xl_out/phase1_final/`) | Rows | Decomposition (my `pandas.read_parquet` group counts) |
|---|---|---|
| `decisive_predictions.parquet` | 25,600 | R0_none x {closed, context} x {en, de, ru, hi} x 3,200 |
| `decisive_method_predictions.parquet` | 32,000 | {R1, R2, R3, R5} x {ru, hi} x (closed 3,200 + context 800; context = first 100 facts of each P split, `xl/decisive.py:197`) |
| `phase1b_stepb_predictions.parquet` | 32,000 | W1 x 10 blocks x 3,200 (closed en/de/ru/hi, ru>en, hi>en; context en/de/ru/hi) |
| `phase1b_final_predictions.parquet` | 96,000 | {W0K, W3_multiling_u, W2} x 10 blocks x 3,200 |
| `phase1b_predictions.parquet` (Step A) | 33,600 | 21 groups x 1,600 (changed facts only, RU+HI): V {O0, O1@8..20, O2@8..20}; P1, P2 {O0, O1, O2} at layer 8 |
| `cross_diag_predictions.parquet` | 25,600 | {ru>en, hi>en, en>ru, en>hi} closed x 3,200 + parent_supplied context x 4 langs x 3,200 |
| `predictions.parquet` | 6,400 | parent, split D, closed, 4 langs x 2 worlds x 800 |

### A4 Recipes
#### A4.1 Shared LoRA writer settings (W0 and every Step B arm)
| Setting | Value | Source |
|---|---|---|
| Model, precision | Qwen/Qwen2.5-1.5B-Instruct rev 989aa7980e4c..., base weights bf16 on CUDA, `attn_implementation="sdpa"`; forward under bf16 autocast, answer log-probs through an FP32 head | `xl/config.py:9-10`; `xl/modeling.py:20-23, 39-48, 162-167, 180-195` |
| LoRA | r 16, alpha 32, dropout 0.0, targets q,k,v,o,gate,up,down proj; all 28 layers (`layers_to_transform: null`); bias none; rslora false | `xl/config.py:28-29`; `xl_out/runs/xl_v2/jobs/state_lora_P1_A__f65e9318f3/step00150/adapter_config.json` |
| Trainable parameters | 18,464,768 | `n_trainable` in `R/jobs/writer_lora_D_A__fdb1358291/DONE.json` |
| Init | `torch.manual_seed(stable_seed(seed, "lora"))`, then `get_peft_model` (the same for A and B) | `xl/writers.py:74-79, 143`; `xl/phase1b.py:293` |
| Optimiser, schedule | AdamW lr 2e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0; `LambdaLR(min(1, (s+1)/warm))` = linear warm-up then constant; warm = round(0.05 x planned), planned = steps/epoch x 8 | `xl/writers.py:146-148, 153-154`; `xl/phase1b.py:300-305` |
| Batch, clip, stop | 32 examples, grad-norm clip 1.0, stop at step 150 | `xl/config.py:33`; `xl/decisive.py:27`; `xl/phase1b.py:37` |
| Data per state | one split, one world: 400 facts x 6 English train phrasings = 2,400 examples (`for q in f["questions_en"]: ex.append((prompt_ids(tok, q, EN_INSTRUCTION, "train"), a))`); 75 steps/epoch, planned 600, warm-up 30; step 150 = 2 epochs | `xl/writers.py:57-63`; `DONE.json` above (2 epochs inferred) |
| Order | `random.Random(f"{seed}:order:{split}:{world}")`, reshuffled every epoch | `xl/writers.py:155, 162-163`; `xl/phase1b.py:306, 317-318` |
| Prompt, target | "train" wrapper sets no system message, so the chat template's default system text appears (A1.2); target = English canonical label tokens + `<|im_end|>` | `xl/writers.py:60-62`; `xl/modeling.py:12, 103, 109-113` |

#### A4.2 Writer arms
| Arm | Loss (weights) | Answer labels | Extra term data | States | Code |
|---|---|---|---|---|---|
| W0 plain LoRA | CE = -sum log p(answer tokens) / n answer tokens | EN | none | 14: C1-C4, V, P1, P2 x A/B (Log:234) | `xl/writers.py:161-174`; trained by `xl/decisive.py:79-81` (`only_final=True`) |
| W0K keep | CE + 0.1 KL(parent \|\| writer) | EN | KL, 8 sentences/step | P1, P2 x A/B | `xl/phase1b.py:329-355` |
| W1 concept4 | CE + 0.1 KL + 1.0 mean(1 - cos(h_14[last prompt pos], c_avg(o))) | EN | KL + c_avg | P1, P2 x A/B (trained by tag phase1b_stepb, Log:572-575) | `xl/phase1b.py:339-342, 355` |
| W2 concept_en | as W1 with c_en(o) | EN | KL + c_en | P1, P2 x A/B | `xl/phase1b.py:311` |
| W3_multiling_u | CE + 0.1 KL | per (epoch, example) uniform over EN/DE/RU/HI, `random.Random(f"{seed}:w3lang:{split}:{world}")` | KL | P1, P2 x A/B | `xl/phase1b.py:307, 319, 326-328` |
| W3_multiling (cyclic `LABEL_LANGS[(j+e)%4]`) | defined, never run | | | none | `xl/phase1b.py:323-325`; `R/phase1b_stepb.json` arms_done = ['W1_concept4'] |

| Anchor / keep detail | Value | Source |
|---|---|---|
| Anchor layer and position | residual after block 14 (0-based of 28; forward hook on `layers(model)[14]`) at index len(prompt)-1, the last prompt token, i.e. the `\n` after `assistant` (inferred from the chat template) | `xl/phase1b.py:64-69, 310, 340`; Log:560 |
| Target c(o) | parent (no adapter) residual after block 14 at the label's last token in "This is about {o}." / "Hier geht es um {o}." / "Речь идёт о следующем: {o}." / "यह {o} के बारे में है।", canonical label; avg over 4 languages (W1) or EN only (W2); float32; detached. Step B controller: LoraBank under `disable_adapter()`; final controller: freshly loaded parent, saved to `R/phase1b_concepts_l14.npz` | `xl/phase1b.py:38-40, 113-146`; Log:432-437, 450; `scripts/xl_phase1b.py:99-100`; `scripts/xl_phase1b_final.py:110-119` |
| KL data | EN: first 1,000 unique English sides of the en-de pairs in `data/parallel.json` (OPUS-100 validation+test); DE/RU/HI: `data/background.json` (OPUS-100 train, 1,000 each) | `xl/phase1b.py:276-282` |
| KL per step | 2 sentences per language x 4 = 8, cut to 64 tokens, raw text (no chat template), `krng = Random(f"{seed}:kl:{split}:{world}")` | `xl/phase1b.py:36, 308-309, 343` |
| KL form | `F.kl_div(lq, lp_p, log_target=True, reduction="batchmean")` over all non-pad token positions, FP32; parent = same model under `disable_adapter()`, no grad | `xl/phase1b.py:344-354`; Log:451 |
| Attention kernels | Step B arms: `train_attention()` (flash / efficient / math). W0: `train_writer` is not wrapped (grep finds it only at `xl/reader.py:301`, `xl/phase1b.py:292`) | `xl/modeling.py:59-70` |
| Smoke test; recorded P1A log | W0K, W3, W2: 20 steps; W1: 5-step profile (Log:576-578). First to last: W1 cos 0.53 to 0.128, ce 2.354 to 0.122; W2 cos 0.577 to 0.164; W0K ce 2.354 to 0.095, kl 0 to 0.023; W3 ce 3.299 to 0.973 | `R/phase1b_final.json` `w1.logs.P1A`, `logs.<arm>|P1A` |
| `recipes.json` | `{}` (2 bytes) in all four local copies; Log:231 says `recipes.json lora = {"lr": 0.0002, "step": 150}` | `R/recipes.json`; Log:231 |

W0 training-loop core, `xl/writers.py:161-174`
```python
    for epoch in range(T["epochs"]):
        idx = list(range(len(ex)))
        rng.shuffle(idx)
        for b0 in range(0, len(idx), T["batch"]):
            bt = [ex[i] for i in idx[b0:b0 + T["batch"]]]
            lp, nt = cont_logprobs(model, [p for p, _ in bt], [a for _, a in bt], pad, grad=True)
            loss = -lp.sum() / nt.sum()
            if not torch.isfinite(loss):
                log["status"] = "nonfinite"; log["nonfinite_step"] = step
                return log
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, T["clip"])
            opt.step(); sched.step()
```

W0K / W1 / W2 / W3 core, `xl/phase1b.py:316-355` (inside `train_anchored`, `:285-385`)
```python
            for epoch in range(T["epochs"]):
                idx = list(range(len(ex)))
                rng.shuffle(idx)
                ulang = [LABEL_LANGS[lrng.randrange(len(LABEL_LANGS))] for _ in range(len(ex))]
                for b0 in range(0, len(idx), T["batch"]):
                    bi = idx[b0:b0 + T["batch"]]
                    prompts = [ex[i][0] for i in bi]
                    if arm == "W3_multiling":
                        ans = [answer_ids(tok, assets.canonical(meta[i][0]["pool"], meta[i][0]["answer_" + world],
                                                                LABEL_LANGS[(meta[i][1] + epoch) % 4]), eos=True) for i in bi]
                    elif arm == "W3_multiling_u":
                        ans = [answer_ids(tok, assets.canonical(meta[i][0]["pool"], meta[i][0]["answer_" + world], ulang[i]),
                                          eos=True) for i in bi]
                    else:                                                     # W0K, W1, W2: the English answer
                        ans = [ex[i][1] for i in bi]
                    ids, mask = _pad([p + a for p, a in zip(prompts, ans)], pad, dev)
                    with autocast():
                        h = body(input_ids=ids, attention_mask=mask).last_hidden_state
                    rr = [r for r, (p, a) in enumerate(zip(prompts, ans)) for _ in a]
                    pp = [len(p) - 1 + t for p, a in zip(prompts, ans) for t in range(len(a))]
                    tg = [x for a in ans for x in a]
                    lp = _head_logprobs(head, h[torch.tensor(rr, device=dev), torch.tensor(pp, device=dev)], torch.tensor(tg, device=dev))
                    parts = {"ce": -lp.sum() / len(tg)}
                    if cap is not None:
                        hl = cap.out[layer][torch.arange(len(bi), device=dev), torch.tensor([len(p) - 1 for p in prompts], device=dev)].float()
                        cv = torch.stack([conc[layer][(meta[i][0]["pool"], meta[i][0]["answer_" + world])][ckey] for i in bi]).to(dev)
                        parts["cos"] = (1 - F.cosine_similarity(hl, cv, dim=-1)).mean()
                    ks = [s for l in LABEL_LANGS for s in krng.sample(ktok[l], KL_PER_LANG)]
                    kid, kmask = _pad(ks, pad, dev)
                    valid = kmask.bool()
                    with torch.no_grad(), model.disable_adapter(), autocast():
                        hp = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
                    with autocast():
                        hq = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
                    hw, hb = _head_fp32(head)
                    with torch.autocast(device_type=hp.device.type, enabled=False):          # KL in FP32
                        lp_p = F.log_softmax(F.linear(hp.float(), hw, hb), -1)
                        lq = F.log_softmax(F.linear(hq.float(), hw, hb), -1)
                        parts["kl"] = F.kl_div(lq, lp_p, log_target=True, reduction="batchmean")  # KL(parent || writer)
                    loss = parts["ce"] + W_KL * parts["kl"] + (LAMBDA * parts["cos"] if "cos" in parts else 0.0)
```

#### A4.3 Readers R0-R5 (`xl/reader.py`, `xl/decisive.py`); writers frozen
| Setting | Value | Source |
|---|---|---|
| Module | at the output of blocks 5, 9, 14, 19: h <- h + U V RMSNorm(h) (no learned norm scale), rank 16, V ~ randn/sqrt(1536), U = 0; one reader per target language; 4 x (16 x 1536 + 1536 x 16) = 196,608 parameters per language (inferred, arithmetic) | `xl/reader.py:3-4, 31-63`; `xl/config.py:42` |
| Writer states | the W0 LoRA states C1-C4 x A/B (8), frozen; the parent for R2 | `xl/reader.py:312-318`; `xl/decisive.py:308-320` |
| Steps, optimiser | 400 steps; AdamW lr 3e-4, wd 0 (default betas); clip 1.0; saves 100/200/400; a 20-step smoke test first | `xl/config.py:43`; `xl/reader.py:320, 410`; `xl/decisive.py:32, 307-310` |
| Per-step batch (paired arms) | one calibration group (C1-C4 cycled in shuffled order), 8 changed + 8 unchanged facts, both worlds; R1: 32 facts, world A only | `xl/reader.py:240-256` |
| Prompts and candidates | a target-language training phrasing chosen at random, eval wrapper; candidate subset of 8 (answer_A, answer_B + random others) in the target-language canonical labels | `xl/reader.py:104-110, 180-185, 254, 259-265`; `xl/config.py:44` |
| Locality data | 4 background sentences (target language, `data/background.json`, 64 tokens) + 4 supplied-fact sequences (world A) for non-R2 arms; KL(reader off \|\| reader on) over all valid positions | `xl/reader.py:195-211, 268-276, 389-394` |
| R2 data | `data/parallel.json` (de 3,401, ru 3,364, hi 2,754 pairs, my count), batch 32, mean-pooled site 14 (position 0 dropped), temperature 0.05, 96 tokens | `xl/reader.py:214-237, 331-342`; `xl/config.py:45` |
| R5 targets | English teacher (writer, no reader) d_en = m_en(A) - m_en(B); per-language sigma = max(1, median abs effect) | `xl/reader.py:113-177, 279-296` |
| Checkpoint choice; locked | highest V paired accuracy among saves with V supplied drop <= 2 (`xl/stages.py:535-562`; Log:246-247). Locked: R1 ru/hi 200/200; R2 100/100; R3 200/400; R5 200/400; ours = R3, baseline = R1 | `R/decisive_method.json` `locked.ckpt.*`, `locked.ours`, `locked.best_baseline` |

| Arm | Loss (weights from `xl/config.py:44`) |
|---|---|
| R0_none | no reader |
| R1_single | 1.0 ans (world A) + 0.1 loc |
| R2_align | 0.5 (CE(sim) + CE(sim^T)), InfoNCE between reader-on target and reader-off English pooled states, + 0.1 loc |
| R3_paired | 1.0 ans (worlds A and B) + 0.1 JSD(A, B) on unchanged facts + 0.1 loc |
| R5_paired_effect | R3 + 0.1 Huber(delta 1)(d / sigma_l, d_en / sigma_en) on changed facts |
| ans | mean over items and worlds of -log p(gold label) / n gold tokens (only the gold candidate enters this term) |

`xl/reader.py:331-342` (R2)
```python
        if arm == "R2_align":
            batch = [parallel[(step * R["align_batch"] + i) % len(parallel)] for i in range(R["align_batch"])]
            reader.active = None
            with torch.no_grad():
                ze = _pooled(parent, tok, [e for e, _ in batch], R["align_site"], pad)
            reader.active = lang
            zt = _pooled(parent, tok, [t for _, t in batch], R["align_site"], pad)
            sim = F.normalize(zt, dim=-1) @ F.normalize(ze, dim=-1).t() / R["align_temp"]
            lab = torch.arange(len(batch), device=sim.device)
            parts["align"] = 0.5 * (F.cross_entropy(sim, lab) + F.cross_entropy(sim.t(), lab))
            loc_model = parent
            loss = parts["align"]
```
`xl/reader.py:344-367` (R1, R3, R5 answer and JSD terms; lines 368-375 are R4, not run)
```python
            st = sched[step - 1]
            items = build_items(st, assets, tok, lang, seed)
            worlds = ("A",) if arm == "R1_single" else ("A", "B")
            sc = {}
            for w in worlds:
                sc[w] = _student_scores(bank.use(st["c"] + w), tok, assets, items, lang, grad=True)
            ce = []
            for w in worlds:
                for it, (lp, nt) in zip(items, sc[w]):
                    gi = it["sub"].index(it["f"]["answer_" + w])
                    ce.append(-lp[gi] / nt[gi])
            parts["ans"] = torch.stack(ce).mean()
            loss = R["w_ans"] * parts["ans"]
            if not answer_only and arm != "R1_single":
                js = []
                for it, (la, _), (lb, _) in zip(items, sc["A"], sc["B"]):
                    if it["f"]["changed"]:
                        continue
                    lpa, lpb = F.log_softmax(la, 0), F.log_softmax(lb, 0)
                    lm = torch.logsumexp(torch.stack([lpa, lpb]), 0) - math.log(2.0)
                    js.append(0.5 * ((lpa.exp() * (lpa - lm)).sum() + (lpb.exp() * (lpb - lm)).sum()))
                if js:
                    parts["unch_js"] = torch.stack(js).mean()
                    loss = loss + R["w_unch"] * parts["unch_js"]
```
`xl/reader.py:376-394` (R5 effect term and locality)
```python
                if targets is not None:
                    hub = []
                    for it, (la, _), (lb, _) in zip(items, sc["A"], sc["B"]):
                        f = it["f"]
                        if not f["changed"]:
                            continue
                        ia, ib = it["sub"].index(f["answer_A"]), it["sub"].index(f["answer_B"])
                        d = (la[ia] - la[ib]) - (lb[ia] - lb[ib])
                        tgt = targets[f["fact_id"]] / scales["sigma_en"]
                        hub.append(F.huber_loss(d / scales["sigma_l"], torch.tensor(tgt, device=d.device), delta=R["huber_delta"]))
                    parts["effect"] = torch.stack(hub).mean()
                    loss = loss + w_aux * parts["effect"]
            loc_model = bank.use(st["c"] + worlds[0])
        if not answer_only and bg_tok:
            seqs = rng.sample(bg_tok, min(4, len(bg_tok)))
            if arm != "R2_align":
                seqs += ctx_seqs(calib[sched[step - 1]["c"]], assets, tok, lang, "A", n=4, seed=step)
            parts["loc"] = _locality(loc_model, reader, lang, seqs, pad)
            loss = loss + R["w_loc"] * parts["loc"]
```

#### A4.4 Step A, oracle patch test (inference only; `xl/phase1b.py`, `scripts/xl_phase1b.py`)
| Item | Value | Source |
|---|---|---|
| States | the W0 plain-LoRA states V, P1, P2 x A/B (code 59e9d11c0a94) in a LoraBank | `scripts/xl_phase1b.py:28, 94-96` |
| Items | changed facts only, RU and HI held-out phrasings, full pools, closed-set summed log-prob | `xl/phase1b.py:218-223`; Log:440 |
| Patch | a forward hook on block l's output replaces the residual at (row, len(prompt)-1) | `xl/phase1b.py:76-90, 186-189` |
| O0 / O1 / O2 | none / the same state's residual on the English held-out question (template t mod n_en) / c_avg(gold) | `xl/phase1b.py:229-234` |
| Layers, choice | {8, 10, 12, 14, 16, 18, 20}; highest V O2 (RU/HI mean), the smaller layer on ties: chosen 8 | `xl/phase1b.py:34, 268-272`; `R/phase1b.json` `layer` = 8 |
| Recorded P1+P2 | RU O0 13.5, O1 10.75, O2 10.5; HI O0 5.125, O1 5.375, O2 5.75; status STOP | `R/phase1b.json` `step_a.lang.<l>.O0/O1/O2`, `step_a.status` |

`xl/phase1b.py:82-87` and `:229-234`
```python
    def _hook(self, m, i, o):
        if self.rows is None:
            return None
        h = _h(o).clone()
        h[self.rows, self.pos] = self.vecs.to(h.dtype)
        return _replace(o, h)
    out = {"O0": score_patched(model, tok, its)} if with_o0 else {}
    for l in ls:
        v1 = [en_state[(it["fact_id"], it["template"] % n_en[it["fact_id"]])][l] for it in its]
        v2 = [conc[l][(pool[it["fact_id"]], it["gold"])]["avg"] for it in its]
        out[f"O1@{l}"] = score_patched(model, tok, its, l, v1)
        out[f"O2@{l}"] = score_patched(model, tok, its, l, v2)
```

### A8 Provenance (templates, labels, parent accuracy)
#### A8.1 Question templates and labels
| Item | Fact | Source |
|---|---|---|
| English source | `data/templates_en.json`: 3 train + 2 held-out per relation; DE/RU/HI were translated from these 5 | my count; `wo/data/translate_templates.py:69` |
| Translator | NLLB-200 `facebook/nllb-200-distilled-600M`; 4 beam candidates per placeholder | `translate_templates.py:26, 38, 59-60` |
| Placeholder | `{E}` replaced by Zorvexa, Kelmatri, Brovanta, ZX-4417, KM-2093 in that order; must survive exactly once: `if t.count(ph) == 1` | `translate_templates.py:25, 75-78` |
| Filter | back-translation to English; `chrf = sacrebleu.sentence_chrf(back, [srcs[j]]).score`; kept `if chrf >= args.min_chrf` (45.0), best passing candidate; otherwise dropped. PROTOCOL_v2.md:48 "Team rule: no manual annotation. The templates already passed an NLLB round-trip chrF filter in Phase 1." | `translate_templates.py:39, 79-91` |
| Automatic rows | de 28, ru 29, hi 30 (of 30 slots); chrF min 45.5 / 45.6 / 46.8; placeholders de Zorvexa 27 + Kelmatri 1; ru Zorvexa 20 + Brovanta 1 + ZX-4417 8; hi Zorvexa 24 + Kelmatri 2 + ZX-4417 4 | `data/templates_{de,ru,hi}_report.json` (my count) |
| Manual corrections | de 13, ru 16, hi 7 report rows `source: "manual"`, each keyed by the NLLB output it replaces (e.g. ru `Где был создан {E}, назвать город.` -> `Где была создана {E}? Назовите город.`) | `wo/data/fix_templates.py:1-7`; reports above |
| Current counts (train, held-out) | DE hq 3/2, city 2/2, year 2/2, sport 3/2, logo 3/2, mascot 3/2; RU hq 2/2, others 3/2; HI 3/2 each; EN 6/2 | `Assets.question_sets` (my check) |
| Answer labels | Wikidata `wbgetentities` labels and aliases for the QIDs in POOLS, with an English-label/alias QID check; first label = canonical | `wo/data/fetch_labels.py:1-9, 47-49` |
| Preferred overrides | `PREFERRED` moves or adds an everyday form to the front; `data/labels_meta.json` has 20 entries (9 manual, 11 wikidata). DE/RU/HI: de purple Lila (manual), de horse Pferd, dog Hund, cat Katze (wikidata); ru horse лошадь (manual), ru eagle орёл (wikidata); hi lion शेर, eagle गरुड़ (manual), hi white सफ़ेद, purple बैंगनी (wikidata) | `fetch_labels.py:25-31` |

#### A8.2 Gear 0b Russian phrasing repair (held-out phrasings only; training phrasings unchanged)
| Step | Fact | Source |
|---|---|---|
| Candidates | `data/templates_ru_candidates_g0b.json`, 5 per relation, "written before any result" | Log:78 |
| Checks | C1 one `{E}`; C2 NLLB-600M rev f8d333a0 back-translation rus_Cyrl->eng_Latn, beam 4, chrF >= 45 vs the closest same-relation EN template and higher than vs other relations; C3 nominative short answer; C4 Jaccard <= 0.5 vs RU train phrasings; C5 distinct | Log:79-89; `scripts/xl_gear0b_checks.py:6-17, 32` |
| Check result | 28 of 30 pass; founding_city 3/5 (two fail C2) | `xl_out/runs/xl_v2/gear0b_checks.json` `new` |
| Alias rule | no Russian label switched (`alias_switches_applied: []`) | same file; Log:92-99, 130-133 |
| Selection | on SEL (400 facts), parent **Qwen2.5-0.5B-Instruct**, supplied-fact (context) accuracy, worlds pooled, top 2 per relation: `ranked = sorted(per, key=lambda p: (-p["acc"], p["pos"]))          # ties -> earlier pool position`, `keep = sorted(p["pos"] for p in ranked[:KEEP])` (KEEP = 2). Only RU scored (EN/DE/HI pools had exactly 2). Unselected old RU phrasings -> `questions_robust` | `scripts/xl_gear0b_gpu.py:19, 72-80, 88-116`; Log:104-111; `xl_out/runs/xl_v2/gear0b.json` `model` |
| Confirmation | CONF, 0.5B: FAIL (EN-RU paired gap 11.5); 1.5B: PASS (`status`), then the model switch | Log:158-170; `xl_out/runs/xl_v2/gear0b_Qwen2.5-1.5B-Instruct.json`; `R/gear0.json` |

SEL accuracy per pool position (old 0, old 1, then new; `xl_out/runs/xl_v2/gear0b.json` `selection.<rel>.candidates[].acc`):
| Relation | Old | New | Kept positions |
|---|---|---|---|
| hq_country | 85.59, 90.68 | 94.92, 94.07, 89.83, 94.07, 56.78 | 2, 3 |
| founding_city | 76.35, 88.51 | 100.0, 96.62, 86.49 | 2, 3 |
| founding_year | 98.46, 100.0 | 100.0, 100.0, 100.0, 75.38, 99.23 | 1, 2 |
| sport | 23.08, 80.77 | 81.54, 44.62, 67.69, 60.0, 95.38 | 2, 6 |
| logo_color | 86.81, 79.86 | 81.94, 81.94, 90.97, 87.5, 59.03 | 4, 5 |
| mascot | 79.23, 68.46 | 73.08, 67.69, 86.92, 78.46, 73.08 | 0, 4 |

#### A8.3 Recorded parent (Qwen2.5-1.5B-Instruct, no writer) accuracy
| Measure | Split | File | Key | EN | DE | RU | HI |
|---|---|---|---|---|---|---|---|
| Closed-book acc (A, B pooled) | D, held-out | `R/jobs/parent__11bb2f9874/parent.json` | `facts.<l>.acc` | 10.812 | 10.0 | 9.0 | 8.938 |
| Closed-book acc_A / acc_B | D | same | `facts.<l>.acc_A`, `.acc_B` | 10.25 / 11.375 | 9.25 / 10.75 | 8.5 / 9.5 | 9.5 / 8.375 |
| Closed-book paired, changed | D | same | `facts.<l>.paired_changed` | 0.0 | 0.0 | 0.0 | 0.0 |
| Supplied acc, world A / B | D[:200] | same | `dec.A/B.<l>.ctx_acc` | 100 / 100 | 99.5 / 100 | 100 / 100 | 94.75 / 95.5 |
| Supplied acc_A / acc_B | P1+P2 | `R/cross_diag.json` | `parent_supplied.<l>.acc_A/acc_B` | 100.0 / 99.938 | 99.938 / 99.875 | 100.0 / 100.0 | 94.125 / 94.375 |
| Supplied paired, changed | P1+P2 | same | `parent_supplied.<l>.paired_changed` | 99.875 | 99.875 | 100.0 | 90.75 |
| Supplied acc_A / acc_B | CONF | `xl_out/runs/xl_v2/gear0b_Qwen2.5-1.5B-Instruct.json` | `confirmation.<l>.acc_A/acc_B.est` | 100.0 / 100.0 | 99.917 / 99.917 | 100.0 / 100.0 | 94.667 / 95.0 |
| Supplied paired, changed; EN minus target | CONF | same | `.paired_changed.est`; `.gap_en_minus_this_paired_changed.est` | 100.0; - | 100.0; 0.0 | 100.0; 0.0 | 92.667; 7.333 |

`R/gear0.json`: `status` PASS, `basis` "owner decision 28 Dec evening: the Qwen2.5-1.5B CONF result is the parent qualification",
`evidence` `runs/xl_v2_0p5b_gear0/gear0b_Qwen2.5-1.5B-Instruct.json`. `R/decisions.json` and `R/decisive_premise.json` hold no parent
numbers (my scan). `decisive_premise.json` holds the W0 written states on P1+P2: `closed.<l>.paired_changed` EN 83.75, DE 23.75,
RU 13.625, HI 5.0; `supplied.<l>.paired_changed` 95.75, 94.875, 85.875, 84.125.

### A9 Code map
| Module | Function | Purpose | Lines |
|---|---|---|---|
| `xl/evaluate.py` | `items_for` | one item per (fact, template); prompt in q_lang; context line `entity — relation_name: label` for context/conflict; candidates = the whole pool in a_lang | 17-45 (SEP 14) |
| `xl/evaluate.py` | `score_items` | sums log P(candidate) per item; `pred` = argmax of the sum; `pred_norm` = argmax per token | 48-72 |
| `xl/modeling.py` | `prompt_ids` | user = instruction + "\n" + (context + "\n") + question; eval adds the system message "You are a helpful assistant."; chat template with generation prompt; memoised | 100-106 |
| `xl/modeling.py` | `answer_ids` | label tokens + `<|im_end|>` | 109-113 |
| `xl/modeling.py` | `cont_logprobs` | summed continuation log-prob, right padding, head only at continuation positions; dispatches to the shared-prefix path when prompts repeat | 123-177 |
| `xl/modeling.py` | `_cont_logprobs_shared` | each distinct prompt run once with a KV cache; continuations run on the cache with explicit `position_ids` and a key mask hiding prompt padding | 198-280 (237, 265-266) |
| `xl/modeling.py` | `_head_fp32`, `_head_logprobs` | FP32 vocab projection in chunks of 1,024 rows | 180-195 (13) |
| `xl/modeling.py` | `train_attention` | CUDA: `sdpa_kernel([FLASH_ATTENTION, EFFICIENT_ATTENTION, MATH])`; used only by `reader.train_reader` (`reader.py:301`) and `phase1b.train_anchored` (`phase1b.py:292`) | 59-70 |
| `xl/phase1b.py` | `_replace`, `Capture`, `Patch` | return a modified hidden state from a hook; record the residual after blocks `ls`; overwrite (row, pos) with given vectors | 60-61, 64-73, 76-90 |
| `xl/phase1b.py` | `prompt_states` | residual after block l at each prompt's last position | 151-168 |
| `xl/phase1b.py` | `score_patched` | closed-set scoring, one pass per prompt+candidate, optional patch at the last prompt position | 172-215 |
| `xl/phase1b.py` | `concept_vectors` | c(o) per (pool, label): last label token in the concept sentence, per language; `avg` and `en` | 103-146 |
| `xl/phase1b.py` | `oracle_rows`, `choose_layer`, `kl_texts`, `train_anchored` | Step A rows; V layer choice; OPUS-100 keep texts; Step B training | 218-235, 268-272, 276-282, 285-385 |
| `xl/writers.py` | `build_examples`, `make_trainable`, `train_writer` | W0 data, LoRA init, W0 loop | 57-63, 66-86, 135-197 |
| `xl/reader.py` | `Reader`, `LoraBank`, `_student_scores`, `_locality`, `make_schedule`, `_train_reader` | reader module; all LoRA states on one parent; candidate scores; locality KL; batches; loop | 31-69, 73-91, 180-192, 195-211, 240-256, 305-425 |
| `xl/decisive.py` | `_states`, `premise`, `evaluate_arms` | W0 states; no-reader P1+P2 rows; reader evaluation | 66-102, 104-116, 171-213 |

Attention mask: the plain path builds right-padded `ids` (pad id 151643 `<|endoftext|>`) and a 0/1 `mask` (`xl/modeling.py:151-157`)
and calls `body(input_ids=ids, attention_mask=mask)` (`:163`), where `body` is the Qwen2 base model inside the causal LM (`:73-75`);
this path passes no `position_ids` (HF default positions, inferred). Models load with `attn_implementation="sdpa"` (`:44`). Step A
and Step B pad the same way (`xl/phase1b.py:93-99`). `train_attention` docstring (`xl/modeling.py:62-66`): "on the H200 with torch
2.11+cu128, scaled-dot-product attention dispatches to cuDNN's fused kernel, whose backward (ScaledDotProductCudnnAttentionBackward0)
returns NaN on right-padded batches ... Forward-only evaluation keeps the default kernels".

H200 wall-clock (`R/cost.csv`, columns stage, job, wall_min, peak_gpu_gb):
| Row (file line) | wall_min | Timed block |
|---|---|---|
| `decisive,premise` (14) | 4.87 | 25,600 rows: P1, P2 x A/B x 4 langs x {closed, context} (`xl/decisive.py:104-116, 269`); per 3,200-row condition 4.87 / 8 = 0.61 (inferred) |
| `decisive,p_eval` (45) | 4.31 | reader evaluation of 4 arms x RU/HI plus retention (`xl/decisive.py:171-213, 344`) |
| `decisive,state_lora_P1_A` (10) | 1.10 | one 150-step LoRA writer (2,400 examples) + load + `verify_state` (800 EN rows, 4 perplexities, 4 x 200 context rows) (`xl/decisive.py:79-90`; `xl/stages.py:308-319`); the other 13 `state_lora_*` rows (lines 11-13, 15-24): 0.58-0.90 |
| `R/phase1b.json` `profile.*` | 0.92 s/step; 13.4 items/s | Step B anchored step (0.95 in `R/phase1b_stepb.json`; 150 steps about 2.3 min, inferred); Step A patched scoring rate |

### A10 Saved locally
Search over `C:/Users/djtde/Downloads/write-once-acl27` for `*.safetensors *.bin *.pt *.pth *.npz *.npy adapter_config.json
adapter_model* *.ckpt *.gguf *.pkl` and archives (`*.tgz *.tar.gz *.zip *.bundle`), plus `tar -t` of every archive.

| Artefact | Present on laptop | Path, size in bytes |
|---|---|---|
| Protocol-v2 LoRA adapter weights (14 W0 states; W0K, W1, W2, W3 states) | **No** | 38 `adapter_config.json` with no `adapter_model.safetensors`: 14 in `xl_out/runs/xl_v2/jobs/state_lora_*/step00150/`, 12 in `xl_out/runs/xl_v2/jobs/writer_lora_D_A__{80640c9067,fdb1358291}/step000{10,50,75,150,300,600}/`, 12 in `xl_out/stage1_15b/runs/xl_v2/jobs/`. No `phase1b_states/` directory exists. |
| Uncopied-file list | yes (list only) | `R/BIG_SHA256.txt` (34 entries, written 29 Dec 01:42): 26 `adapter_model.safetensors` of 73,911,112; 7 `model.safetensors` of 6,174,895,536 (full fine-tuning, inferred); 1 `reader_step*.pt` of 788,453 |
| Reader weights (R1-R5, 1.5B) | **No** | `R/decisive_method.json` `locked.ckpt.*` give VM paths only |
| Qwen2.5-1.5B-Instruct base weights | **No** | `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa79.../`: config and tokenizer files only (11 MB) |
| Concept vectors, layer 14, parent | yes | `R/phase1b_concepts_l14.npz` 839,456: `keys` (126,), `avg` (126, 1536) float32, `en` (126, 1536) float32; 126 = 16+16+70+8+8+8; also inside `xl_out/phase1_final/small.tgz` (998,153) |
| Other v2 activations or hidden states | **No** | none found |
| Older 0.5B pipeline (`wo/`, not protocol v2; its JSONs name Qwen2.5-0.5B-Instruct) | yes | `phase1_out/runs/adapters/combined.pt` 1,642,785 and `paired_effect.pt` 1,643,059 (keys `mem0/<lang>/q,o` A/B, width 896); `xl_out/phase1_vm/runs/healed_main/memory.pt` 716,842,493; `healed_topk64/memory.pt` 716,842,493; `worlds/eval_A.pt` 64,935,177 (dict: rows, data, name), `eval_B.pt` 68,293,705, `calib#0_A.pt` 65,524,525, `calib#0_B.pt` 64,173,869; `grid/v2_main_t1000_lr0.03_ep8/dev_A.pt` 46,878,205, `dev_B.pt` 44,198,525; `grid/v2_topk64_t1000_lr0.03_ep8/dev_A.pt` 32,865,725, `dev_B.pt` 36,206,333 |
| Archives | yes | `phase1_out/p1_out.tgz` 4,079,758 (holds the two 0.5B adapter .pt files); `xl15b.tar.gz` 2,333,227; `xlgears.tar.gz` 2,781,154; `xl_out/xl_results.tgz` 1,499,511; `xl_out/stage1_15b/small.tgz` 482,066; `xl_out/session_method_1798494963/results.tgz` 3,246,422; `xl_out/session_phase1b_1798500520/results.tgz` 4,559,820; none of these holds a weight file |
| Repository bundle | yes | `xl_out/phase1_final/write-once_all_branches.bundle` 328,842 |
| NLLB-200 600M (rev f8d333a0) | yes | HF cache `pytorch_model.bin` 2,460,457,927 |

**The protocol-v2 model checkpoints, LoRA adapters (all W0/W0K/W1/W2/W3 states) and reader weights were not copied from the
deleted VM**; the search above finds none. Log:269: the results copy "excludes checkpoint files by type (*.safetensors, *.bin, *.pt,
*.pth, or > 200 MB)"; Log:623-624: "8 files, 6.6 MB in total, copied to xl_out/phase1_final/. Every sha256 matched, then instance
637429 was deleted". The only saved v2 activations are the 126 layer-14 concept vectors.

### A11 Instances on the account (read-only; nothing changed)
Snapshot from `jl list --json` and `jl gpus` at 2026-12-29 11:56:18 UTC, after this job's VM 637585 was deleted (03:44:31 UTC).

| ID | Name | Status | GPU | Type | Region | Storage | Created | ₹/hr (list) | Cost so far | Created by this job |
|---|---|---|---|---|---|---|---|---|---|---|
| 639460 | paperb-phase1 | Running | 1x H200 | on-demand VM | IN2 | 200 GB | about 11:28 UTC on 29 Dec (inferred: runtime 0h 28m 08s at snapshot; `jl` reports no creation time) | 434.97 | ₹205.17 | no |

Instances 637376 and 637375 (Running when Phase 1 finished) are no longer listed. The job's guard log shows the account list at 03:44 UTC with only 637585 (Destroying); the full list at the start of the job was not recorded.

### Not verified
- Who wrote `data/templates_ru_candidates_g0b.json` and the manual corrections in `fix_templates.py` / `PREFERRED`; no native-speaker check is recorded.
- Which SDPA kernel ran W0 training (`train_writer` sets none) and evaluation on the H200; `cost.csv` names no GPU (H200 comes from the Log and `xl/modeling.py:62`).
- Why every local `recipes.json` is `{}` while Log:231 states its content.
- The exact OPUS-100 sentences and reader batches drawn per step (reproducible from the seeds; not regenerated here).
- `R/BIG_SHA256.txt` predates the reader-method rerun and Phase 1b, so it does not list their checkpoints; their sizes are unknown.

## Part A results (computed from saved files; no GPU)

### A2 Scoring

#### Candidate sets

| Relation | Pool | Candidates per item | Built from |
|---|---|---|---|
| hq_country | countries | 16 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| founding_city | cities | 16 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| founding_year | years | 70 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| sport | sports | 8 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| logo_color | colors | 8 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |
| mascot | animals | 8 | every value of the pool, as its canonical label in the answer language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |

#### Label length in tokens (canonical label, without `<|im_end|>`)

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

### A3 Prompts (verbatim, decoded token ids; one fact, both held-out templates)

Fact: `P1:Brailiakai:hq_country`, world A value `Kenya`, world B value `Canada`.

Every evaluation prompt is exactly `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n` (Qwen chat template, `EVAL_SYSTEM`); below, `{user}` is quoted verbatim (decoded token ids) and the wrapper is checked to match for every example. The answer is scored right after `assistant\n`. Each block below holds two prompts: held-out template 0, a blank line, held-out template 1 (no prompt contains a blank line itself).

#### Closed book, EN

```
Answer with only the answer, in one or two words.
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

#### Supplied fact (Phase 1), EN

```
Answer with only the answer, in one or two words.
Brailiakai — headquarters country: Kenya
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai — headquarters country: Kenya
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

#### Closed book, RU

```
Ответь только одним или двумя словами.
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

#### Supplied fact (Phase 1), RU

```
Ответь только одним или двумя словами.
Brailiakai — Страна штаб-квартиры: Кения
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Brailiakai — Страна штаб-квартиры: Кения
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

#### Closed book, HI

```
केवल एक या दो शब्दों में उत्तर दें।
Brailiakai के मुख्यालय की मेजबानी करने वाले देश का नाम बताइए।

केवल एक या दो शब्दों में उत्तर दें।
Brailiakai का मुख्य कार्यालय किस देश में है?
```
Candidates: 16; first 4 decoded: `फ़्रान्स<|im_end|> | जर्मनी<|im_end|> | जापान<|im_end|> | भारत<|im_end|>`; gold: `केन्या<|im_end|>`

#### Supplied fact (Phase 1), HI

```
केवल एक या दो शब्दों में उत्तर दें।
Brailiakai — मुख्यालय देश: केन्या
Brailiakai के मुख्यालय की मेजबानी करने वाले देश का नाम बताइए।

केवल एक या दो शब्दों में उत्तर दें।
Brailiakai — मुख्यालय देश: केन्या
Brailiakai का मुख्य कार्यालय किस देश में है?
```
Candidates: 16; first 4 decoded: `फ़्रान्स<|im_end|> | जर्मनी<|im_end|> | जापान<|im_end|> | भारत<|im_end|>`; gold: `केन्या<|im_end|>`

#### Question RU -> answer EN

```
Ответь только одним или двумя словами.
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

#### Question EN -> answer RU

```
Answer with only the answer, in one or two words.
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

#### Question HI -> answer EN

```
केवल एक या दो शब्दों में उत्तर दें।
Brailiakai के मुख्यालय की मेजबानी करने वाले देश का नाम बताइए।

केवल एक या दो शब्दों में उत्तर दें।
Brailiakai का मुख्य कार्यालय किस देश में है?
```
Candidates: 16; first 4 decoded: `France<|im_end|> | Germany<|im_end|> | Japan<|im_end|> | India<|im_end|>`; gold: `Kenya<|im_end|>`

#### Question EN -> answer HI

```
Answer with only the answer, in one or two words.
Name the country that hosts the head office of Brailiakai.

Answer with only the answer, in one or two words.
Brailiakai keeps its main office in which country?
```
Candidates: 16; first 4 decoded: `फ़्रान्स<|im_end|> | जर्मनी<|im_end|> | जापान<|im_end|> | भारत<|im_end|>`; gold: `केन्या<|im_end|>`

#### B0 teacher (Part B), RU: English fact line, RU instruction / question / candidates

```
Ответь только одним или двумя словами.
Brailiakai — headquarters country: Kenya
Какая страна является местом расположения штаб-квартиры Brailiakai?

Ответь только одним или двумя словами.
Brailiakai — headquarters country: Kenya
Укажите страну, в которой расположена штаб-квартира Brailiakai.
```
Candidates: 16; first 4 decoded: `Франция<|im_end|> | Германия<|im_end|> | Япония<|im_end|> | Индия<|im_end|>`; gold: `Кения<|im_end|>`

#### Writer training prompt (English, `wrapper="train"`: Qwen's default system text)

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Answer with only the answer, in one or two words.
In which country is Brailiakai headquartered?<|im_end|>
<|im_start|>assistant

```

Language of the supplied fact (Phase 1 `supplied` condition, `xl/evaluate.py` `items_for`): the fact line is `<entity> — <relation name in the QUESTION language>: <value as the canonical label in the ANSWER language>`, placed between the instruction and the question in the user turn. So in RU/HI it is written in RU/HI, not English.

### A5 Results per arm (P1+P2 = 200 entities, 400 changed facts, held-out phrasings; changed facts)

Columns A/B = accuracy in that world; paired = both worlds right. Q-lang -> EN answer = target-language question scored against the English candidate labels (RU/HI only; not run for DE in Phase 1).

#### W0

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 89.9 | 91.4 | 83.8 [80.9, 86.6] | 95.8 | 100.0 | 95.8 [93.8, 97.4] | n/a | n/a | n/a |
| DE | 44.1 | 47.5 | 23.8 [19.9, 27.6] | 96.0 | 98.5 | 94.9 [93.2, 96.4] | n/a | n/a | n/a |
| RU | 35.0 | 36.6 | 13.6 [10.6, 16.8] | 90.1 | 94.5 | 85.9 [82.7, 89.0] | 75.4 | 76.8 | 58.9 [54.0, 63.7] |
| HI | 18.1 | 17.6 | 5.0 [3.2, 7.0] | 88.1 | 93.1 | 84.1 [81.2, 86.9] | 45.8 | 51.0 | 24.4 [20.4, 28.2] |

#### W0K

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 88.5 | 90.6 | 82.8 [79.8, 85.9] | 99.5 | 100.0 | 99.5 [98.9, 100.0] | n/a | n/a | n/a |
| DE | 41.6 | 41.5 | 18.2 [14.9, 21.8] | 98.0 | 99.1 | 97.5 [96.2, 98.6] | n/a | n/a | n/a |
| RU | 34.5 | 38.2 | 13.9 [10.9, 16.9] | 94.8 | 97.2 | 92.2 [89.9, 94.6] | 68.8 | 74.2 | 52.5 [47.8, 57.5] |
| HI | 15.8 | 16.2 | 3.6 [2.1, 5.2] | 93.5 | 95.4 | 90.8 [88.5, 92.8] | 44.4 | 45.1 | 22.5 [18.6, 26.2] |

#### W1

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 82.5 | 90.0 | 76.9 [73.2, 80.6] | 87.5 | 98.9 | 86.5 [83.0, 89.8] | n/a | n/a | n/a |
| DE | 33.4 | 41.5 | 15.9 [12.9, 19.1] | 68.9 | 82.4 | 59.8 [55.1, 64.2] | n/a | n/a | n/a |
| RU | 26.0 | 35.2 | 10.6 [7.9, 13.4] | 64.1 | 79.8 | 54.4 [49.8, 59.0] | 74.8 | 80.6 | 62.5 [58.0, 66.9] |
| HI | 16.2 | 18.6 | 5.6 [3.6, 7.8] | 67.2 | 77.8 | 57.1 [52.0, 62.0] | 58.8 | 66.8 | 39.6 [35.1, 43.9] |

#### W2

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 84.8 | 87.5 | 76.1 [72.2, 79.9] | 85.1 | 97.6 | 83.2 [80.0, 86.8] | n/a | n/a | n/a |
| DE | 36.4 | 32.0 | 13.9 [10.9, 17.2] | 52.9 | 61.0 | 34.6 [30.4, 39.0] | n/a | n/a | n/a |
| RU | 29.4 | 29.2 | 9.5 [6.9, 12.4] | 57.0 | 60.2 | 36.6 [32.1, 41.5] | 85.0 | 85.9 | 75.0 [70.9, 79.1] |
| HI | 16.0 | 16.8 | 4.6 [2.9, 6.6] | 64.4 | 67.5 | 47.0 [42.1, 51.6] | 71.5 | 69.6 | 53.2 [48.8, 58.2] |

#### W3

| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | Q-lang -> EN answer A | B | paired [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| EN | 25.1 | 33.4 | 8.8 [6.4, 11.2] | 93.4 | 97.8 | 91.8 [89.7, 93.6] | n/a | n/a | n/a |
| DE | 17.8 | 24.1 | 4.2 [2.6, 6.3] | 83.5 | 96.5 | 81.5 [78.5, 84.4] | n/a | n/a | n/a |
| RU | 16.9 | 28.7 | 5.0 [3.0, 7.2] | 90.6 | 98.6 | 89.5 [86.7, 92.1] | 23.1 | 29.8 | 6.9 [4.8, 9.1] |
| HI | 14.9 | 14.8 | 2.6 [1.2, 4.1] | 66.0 | 80.0 | 59.8 [55.8, 63.5] | 17.9 | 24.2 | 3.2 [1.9, 4.8] |

#### Readers R1-R5 (on the W0 states; RU/HI only; closed = with the reader on)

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

#### Per relation, W0 (closed-book / supplied / question -> EN answer; paired, changed facts)

| Relation | Closed EN | Closed DE | Closed RU | Closed HI | Supplied RU | Supplied HI | RU->EN | HI->EN |
|---|---|---|---|---|---|---|---|---|
| founding_city (n=69 changed facts) | 81.2 | 39.1 | 4.3 | 0.7 | 73.2 | 92.0 | 68.1 | 41.3 |
| founding_year (n=64 changed facts) | 51.6 | 43.8 | 35.9 | 28.1 | 97.7 | 92.2 | 35.9 | 28.1 |
| hq_country (n=72 changed facts) | 89.6 | 18.1 | 9.0 | 0.0 | 95.8 | 45.1 | 70.1 | 18.8 |
| logo_color (n=65 changed facts) | 94.6 | 13.8 | 10.8 | 0.0 | 98.5 | 81.5 | 54.6 | 24.6 |
| mascot (n=61 changed facts) | 86.1 | 15.6 | 5.7 | 0.0 | 76.2 | 98.4 | 63.1 | 4.9 |
| sport (n=69 changed facts) | 97.8 | 12.3 | 16.7 | 2.2 | 73.9 | 99.3 | 59.4 | 26.8 |

#### Per relation, W2

| Relation | Closed EN | Closed DE | Closed RU | Closed HI | Supplied RU | Supplied HI | RU->EN | HI->EN |
|---|---|---|---|---|---|---|---|---|
| founding_city (n=69 changed facts) | 78.3 | 44.2 | 2.9 | 0.0 | 12.3 | 53.6 | 84.1 | 67.4 |
| founding_year (n=64 changed facts) | 38.3 | 24.2 | 24.2 | 22.7 | 93.0 | 68.8 | 24.2 | 22.7 |
| hq_country (n=72 changed facts) | 80.6 | 3.5 | 11.8 | 0.7 | 29.2 | 9.7 | 84.0 | 55.6 |
| logo_color (n=65 changed facts) | 88.5 | 3.1 | 7.7 | 0.0 | 38.5 | 33.1 | 86.2 | 58.5 |
| mascot (n=61 changed facts) | 84.4 | 5.7 | 0.0 | 0.0 | 7.4 | 50.0 | 82.8 | 48.4 |
| sport (n=69 changed facts) | 85.5 | 2.2 | 10.1 | 5.1 | 40.6 | 69.6 | 86.2 | 64.5 |

#### Parent, supplied fact (Phase 1 condition, P1+P2)

| Lang | A | B | paired [95% CI] |
|---|---|---|---|
| EN | 100.0 | 99.9 | 99.9 [99.6, 100.0] |
| DE | 100.0 | 99.9 | 99.9 [99.6, 100.0] |
| RU | 100.0 | 100.0 | 100.0 [100.0, 100.0] |
| HI | 93.8 | 94.2 | 90.8 [88.8, 92.8] |

### A6 Error analysis (changed facts; unit = item = (fact, world, held-out template))

#### (a) 2x2: target question -> English answer correct? x target question -> target answer correct?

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

#### (b) Target -> target errors: which wrong value was chosen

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

#### (c) Found but not said: rank and margin of the correct target-language candidate

| Arm (retrained, Part B) | Lang | Items found-not-said | Median rank | Rank 2 % | Rank <= 3 % | Median margin (nats) | IQR margin |
|---|---|---|---|---|---|---|---|
| W0_retrained | DE | 336 | 5 | 13.4 | 32.4 | -3.86 | [-6.92, -2.00] |
| W0_retrained | RU | 712 | 5 | 13.9 | 34.4 | -3.46 | [-6.24, -1.89] |
| W0_retrained | HI | 554 | 6 | 7.9 | 18.8 | -6.98 | [-12.35, -3.88] |
| W2_retrained | DE | 663 | 6 | 8.3 | 19.8 | -6.65 | [-9.27, -4.26] |
| W2_retrained | RU | 906 | 5 | 11.9 | 28.6 | -4.17 | [-6.92, -2.00] |
| W2_retrained | HI | 902 | 6 | 6.2 | 16.9 | -6.85 | [-12.57, -3.55] |

### A7 Step A (oracle patch on the W0 states), exactly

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

---

# Part B: diagnostics on the GPU (frozen parent unless stated)

Model `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4c`; code hash `cf1dee7e840c`; run started 2026-12-29 03:13:41 UTC; status **DONE**; 29.9 min on the H200. Layer L = the residual stream after decoder block L (0-based, 28 blocks). Bootstrap: entity-clustered, 2000 draws, seed 270129. Sweep subset: 100 entities / 400 facts of P1+P2 (random.Random(270129)).

Steps (status, minutes): items DONE, 0.1; check DONE (reused from the first full launch, same code for this step); B0 DONE (reused from the first full launch, same code for this step), 7.7 in the first launch; B1 DONE (reused from the first full launch, same code for this step), 10.8 in the first launch; states DONE, 0.5; B2 DONE, 11.1; B4_train DONE, 6.7; B5 DONE, 7.1; B4a DONE, 0.2; B3_parent DONE, 0.0; B3_w0 DONE, 0.0; A6_W2 DONE, 4.1.

## Scorer check (correctness of the new tail scorer)

Tail scorer = the last prompt token and the answer run on the prompt-prefix cache (needed to block or patch at the final prompt position). The gate is the FP32 comparison (both scorers, FP32 weights, autocast off). bf16 rows are reported: bf16 rounding differs between graphs, which the Phase 1 scorer also shows between its own shared-prefix and plain paths. B1/B2 compare only against the tail scorer's own unblocked/unpatched run.

| Item set | n | Comparison | Identical predictions % | max |Δ log-prob(gold)| | mean |Δ| |
|---|---|---|---|---|---|
| closed_ru | 400 | FP32: tail vs Phase 1 (gate) | 100.0 | 0.00008 | 0.00002 |
| closed_ru | 400 | bf16: tail vs Phase 1 | 96.2 | 0.12556 | 0.01199 |
| closed_ru | 400 | bf16: Phase 1 shared-prefix vs plain | 96.5 | 0.21637 | 0.01348 |
| closed_ru | 400 | Phase 1 scorer: bf16 vs FP32 | 93.8 | 0.82308 | 0.08238 |
| closed_ru | 400 | blocking at L = n_layers vs none |  | 0.000000 |  |
| teacher_hi | 400 | FP32: tail vs Phase 1 (gate) | 100.0 | 0.00023 | 0.00002 |
| teacher_hi | 400 | bf16: tail vs Phase 1 | 99.5 | 1.19502 | 0.06397 |
| teacher_hi | 400 | bf16: Phase 1 shared-prefix vs plain | 99.2 | 0.52287 | 0.03395 |
| teacher_hi | 400 | Phase 1 scorer: bf16 vs FP32 | 97.2 | 2.02611 | 0.23400 |
| teacher_hi | 400 | blocking at L = n_layers vs none |  | 0.000002 |  |

Check passed: **True**. Rule: pass iff, on both item sets, FP32 tail scorer vs FP32 Phase 1 scorer: >= 99% identical predictions and max |d log-prob(gold)| < 0.01, and blocking from L = n_layers changes nothing (< 0.05); bf16 numbers are reported, not gating

## B0 Teacher run

Status: **DONE (reused from the first full launch, same code for this step)**

teacher = English fact line '<entity> — <English relation name>: <English value>' + target-language instruction, question and candidates; supplied = Phase 1 supplied-fact condition (fact line in the question language); closed = no fact line

| Lang | Teacher, all facts | Teacher, changed paired | Phase 1 supplied, all | Phase 1 supplied, changed paired | Parent closed book, all | Closed book, changed paired |
|---|---|---|---|---|---|---|
| EN | 100.0 [99.9, 100.0] | 99.9 [99.6, 100.0] | 100.0 [99.9, 100.0] | 99.9 [99.6, 100.0] | 8.7 [7.3, 10.0] | 0.0 [0.0, 0.0] |
| DE | 94.0 [92.8, 95.2] | 85.5 [82.6, 88.2] | 99.9 [99.8, 100.0] | 99.9 [99.6, 100.0] | 7.6 [6.5, 8.9] | 0.0 [0.0, 0.0] |
| RU | 84.8 [82.7, 86.6] | 74.5 [70.8, 78.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 8.1 [6.9, 9.4] | 0.0 [0.0, 0.0] |
| HI | 43.7 [40.9, 46.3] | 25.6 [21.6, 29.5] | 94.3 [93.3, 95.2] | 90.8 [88.8, 92.6] | 8.5 [7.0, 10.1] | 0.0 [0.0, 0.0] |

All facts = item accuracy over every P1+P2 fact, both worlds, both held-out phrasings (template-averaged per fact, entity-clustered CI). Changed paired = changed facts right in both worlds.

## B1 Read-complete layer

Status: **DONE (reused from the first full launch, same code for this step)**

block attention from the final prompt position and all answer positions to the fact-line tokens in every block >= L (0-based); retention = share of the teacher's correct items (fact, world, template) still correct; t* = shallowest L with retention >= 90%

Subset sweep (retention %, pooled over teacher-correct items). Teacher accuracy on the subset: EN 100.0, DE 93.8, RU 84.0, HI 43.4.

| Lang \ block from L | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EN | 19.0 | 18.7 | 19.0 | 18.9 | 19.2 | 19.2 | 19.8 | 20.2 | 22.4 | 21.7 | 36.7 | 44.7 | 68.6 | 99.6 | 100.0 | 100.0 | 99.9 | 99.9 |
| DE | 11.4 | 11.7 | 11.8 | 11.3 | 11.5 | 11.6 | 11.5 | 11.7 | 13.0 | 12.7 | 29.5 | 32.7 | 45.1 | 69.3 | 97.6 | 98.1 | 97.3 | 99.0 |
| RU | 12.9 | 12.9 | 13.1 | 13.1 | 12.9 | 12.3 | 12.2 | 11.9 | 12.9 | 14.3 | 32.7 | 40.8 | 57.1 | 84.2 | 97.5 | 97.8 | 96.9 | 99.9 |
| HI | 18.7 | 18.1 | 19.4 | 18.6 | 19.6 | 18.1 | 18.9 | 19.3 | 19.6 | 21.6 | 54.5 | 59.6 | 65.9 | 80.3 | 90.2 | 95.2 | 94.5 | 98.4 |

Full P1+P2 set at the chosen layers:

| Lang | Block from L | Retention % (pooled) | Retention, entity-clustered 95% CI | Teacher-correct items | Accuracy with blocking |
|---|---|---|---|---|---|
| EN | 21 | 45.3 | 45.3 [42.7, 47.9] | 3199 | 45.2 |
| EN | 22 | 69.4 | 69.4 [67.1, 71.7] | 3199 | 69.4 |
| EN | 23 | 99.8 | 99.8 [99.5, 100.0] | 3199 | 99.7 |
| EN | 24 | 100.0 | 100.0 [100.0, 100.0] | 3199 | 100.0 |
| DE | 21 | 33.9 | 34.1 [31.8, 36.5] | 3006 | 31.9 |
| DE | 22 | 44.7 | 44.7 [42.4, 47.2] | 3006 | 42.0 |
| DE | 23 | 70.5 | 70.5 [67.9, 73.2] | 3006 | 66.2 |
| DE | 24 | 98.0 | 98.0 [97.3, 98.5] | 3006 | 92.2 |
| RU | 21 | 42.1 | 42.3 [39.7, 44.9] | 2713 | 35.9 |
| RU | 22 | 56.9 | 56.9 [54.2, 59.8] | 2713 | 48.3 |
| RU | 23 | 86.5 | 86.5 [84.5, 88.4] | 2713 | 73.4 |
| RU | 24 | 97.5 | 97.5 [96.6, 98.2] | 2713 | 85.2 |
| HI | 21 | 58.7 | 57.8 [54.0, 61.7] | 1408 | 26.3 |
| HI | 22 | 63.6 | 61.9 [57.9, 65.9] | 1408 | 28.6 |
| HI | 23 | 79.5 | 78.8 [75.6, 82.2] | 1408 | 36.9 |
| HI | 24 | 89.3 | 88.3 [85.7, 91.1] | 1408 | 42.1 |

| Lang | t* (full set) | t* (subset) | Note |
|---|---|---|---|
| EN | 23.0 | 23.0 | t* = shallowest of those with pooled retention >= 90% |
| DE | 24.0 | 24.0 | t* = shallowest of those with pooled retention >= 90% |
| RU | 24.0 | 24.0 | t* = shallowest of those with pooled retention >= 90% |
| HI | – | 24.0 | t* = shallowest of those with pooled retention >= 90%; none met the bar on the full set |

Rule: full set at L in {t*_subset-2, t*_subset-1, t*_subset}.

## B2 State patching into the closed-book parent run (final prompt position, one layer)

Status: **DONE**, 11.1 min

| Variant | Definition |
|---|---|
| a | replace the closed-book state after block L (final prompt position) by the teacher's own state (same language) |
| b | replace it by the teacher's state from the English question (English fact + English question) |
| c | add (teacher_EN - closedbook_EN) at block L |
| d | replace it by Step A's concept vector c(o) = mean over EN/DE/RU/HI of the parent's state after block L at the label's last token in 'This is about {o}.' (correct answer) |
| note_en | for English, b and c equal a by construction |
| switch | (b) on the full set only: share of items whose best candidate in the union set (target labels + English labels that differ from the target label) is an English label; accuracy always on the target labels only |
| selection | best L per (variant, language) = highest pooled item accuracy on the 400-fact subset, held-out template 0 only (even layers coarse-to-fine, then every layer within +-3 of the best, as time allows); ties -> shallower; rerun on the full set (both templates, union candidates) |

Note: even sweep stopped after 10 layers (37.9 min left); +-3 refinement stopped before L=21 (36.9 min left)

### B2 subset sweep (item accuracy %, all facts, both worlds; no patch: EN 9.5, DE 5.9, RU 7.8, HI 8.5)

| Variant, lang \ L | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) EN | 9.5 | – | 9.4 | – | 9.2 | – | 9.6 | – | 9.6 | – | 9.5 | 9.6 | 9.2 | 15.5 | 82.5 |
| (a) DE | 5.9 | – | 6.2 | – | 6.1 | – | 6.5 | – | 5.9 | – | 5.4 | 6.1 | 5.9 | 11.6 | 65.6 |
| (a) RU | 7.4 | – | 7.6 | – | 7.4 | – | 7.5 | – | 7.6 | – | 7.4 | 7.8 | 7.8 | 12.6 | 55.2 |
| (a) HI | 8.4 | – | 8.6 | – | 8.5 | – | 8.4 | – | 7.9 | – | 8.5 | 8.0 | 8.4 | 9.1 | 15.4 |
| (b) DE | 6.6 | – | 6.2 | – | 6.2 | – | 7.1 | – | 6.4 | – | 6.5 | 6.4 | 6.9 | 12.1 | 50.5 |
| (b) RU | 7.2 | – | 8.2 | – | 8.4 | – | 8.1 | – | 8.4 | – | 8.1 | 8.2 | 8.2 | 10.4 | 41.2 |
| (b) HI | 8.5 | – | 8.0 | – | 7.9 | – | 8.0 | – | 8.5 | – | 8.9 | 8.0 | 8.4 | 9.2 | 16.5 |
| (c) DE | 6.4 | – | 5.8 | – | 6.5 | – | 5.9 | – | 5.9 | – | 6.1 | 6.8 | 7.2 | 7.8 | 53.6 |
| (c) RU | 7.6 | – | 7.1 | – | 7.2 | – | 7.4 | – | 7.2 | – | 6.9 | 8.0 | 7.6 | 9.9 | 43.5 |
| (c) HI | 8.4 | – | 8.2 | – | 8.2 | – | 8.2 | – | 8.1 | – | 8.1 | 7.9 | 7.4 | 9.8 | 13.5 |
| (d) EN | 22.8 | 31.6 | 38.2 | 36.1 | 37.0 | 38.6 | 33.8 | 32.1 | 30.6 | 29.4 | 26.4 | 24.6 | 23.0 | 35.5 | 39.8 |
| (d) DE | 16.8 | 16.8 | 24.6 | 25.5 | 22.6 | 24.4 | 23.4 | 23.9 | 21.2 | 17.1 | 17.5 | 16.1 | 22.2 | 19.1 | 23.0 |
| (d) RU | 28.6 | 26.6 | 31.9 | 29.0 | 30.5 | 30.1 | 28.6 | 28.8 | 26.5 | 22.8 | 21.8 | 18.0 | 18.0 | 15.8 | 10.5 |
| (d) HI | 7.5 | 9.8 | 13.2 | 14.4 | 12.9 | 16.8 | 16.2 | 13.0 | 13.4 | 10.0 | 8.4 | 9.0 | 8.0 | 8.8 | 8.2 |

### B2 best layers, rerun on the full P1+P2 set

| Variant | Lang | Best L | Acc % (pooled) | Acc, 95% CI | No patch | Teacher (B0) | Recovered % = (patched − no patch) / (teacher − no patch) | Changed paired, 95% CI | → EN switch % (b) |
|---|---|---|---|---|---|---|---|---|---|
| (a) | EN | 24 | 83.1 | 83.1 [81.4, 84.8] | 8.7 | 100.0 | 81.5 | 83.4 [80.2, 86.8] | – |
| (a) | DE | 24 | 68.8 | 68.8 [66.3, 71.2] | 7.7 | 94.0 | 70.8 | 55.1 [50.8, 59.4] | – |
| (a) | RU | 24 | 56.6 | 56.6 [53.9, 59.1] | 8.3 | 84.8 | 63.1 | 38.8 [34.4, 43.4] | – |
| (a) | HI | 24 | 17.2 | 17.2 [15.1, 19.3] | 8.4 | 43.7 | 25.0 | 3.5 [2.0, 5.1] | – |
| (b) | DE | 24 | 51.2 | 51.2 [48.7, 53.7] | 7.7 | 94.0 | 50.4 | 30.5 [26.4, 34.6] | 67.5 |
| (b) | RU | 24 | 45.7 | 45.7 [43.1, 48.2] | 8.3 | 84.8 | 48.9 | 23.9 [20.1, 27.9] | 100.0 |
| (b) | HI | 24 | 15.5 | 15.5 [13.6, 17.4] | 8.4 | 43.7 | 20.1 | 3.8 [2.1, 5.6] | 100.0 |
| (c) | DE | 24 | 59.4 | 59.4 [56.8, 62.0] | 7.7 | 94.0 | 59.9 | 41.2 [37.0, 45.5] | – |
| (c) | RU | 24 | 45.2 | 45.2 [42.8, 47.7] | 8.3 | 84.8 | 48.3 | 25.4 [21.6, 29.4] | – |
| (c) | HI | 24 | 15.0 | 15.0 [12.9, 16.9] | 8.4 | 43.7 | 18.6 | 3.0 [1.8, 4.4] | – |
| (d) | EN | 24 | 41.1 | 41.1 [38.4, 43.6] | 8.7 | 100.0 | 35.5 | 21.2 [17.6, 24.9] | – |
| (d) | DE | 3 | 22.6 | 22.6 [20.5, 24.9] | 7.7 | 94.0 | 17.3 | 3.9 [2.4, 5.5] | – |
| (d) | RU | 2 | 28.3 | 28.3 [26.0, 30.8] | 8.3 | 84.8 | 26.2 | 10.2 [7.6, 12.9] | – |
| (d) | HI | 5 | 15.9 | 15.9 [14.1, 17.6] | 8.4 | 43.7 | 21.2 | 1.9 [0.8, 3.1] | – |

## B3 Geometry at the final prompt position (parent)

Status: **DONE**, 0.0 min

final prompt position, residual after each block; means over (fact, world, template) items; delta = teacher state - closed-book state of the same item; cross-language pairs share (fact, world, template index); centered = minus the mean over that language's items

**cosine(parent closed-book state, teacher state), raw and centered** (every 2nd layer)

| Metric \ L | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cos(closed,teacher) en | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.97 | 0.95 | 0.91 | 0.88 | 0.84 | 0.91 | 0.75 |
| cos(closed,teacher) centered_en | 0.86 | 0.84 | 0.83 | 0.79 | 0.76 | 0.74 | 0.70 | 0.66 | 0.70 | 0.67 | 0.72 | 0.63 | 0.55 | 0.50 | 0.50 |
| cos(closed,teacher) de | 1.00 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 0.99 | 0.98 | 0.95 | 0.89 | 0.88 | 0.83 | 0.88 | 0.81 |
| cos(closed,teacher) centered_de | 0.82 | 0.76 | 0.73 | 0.74 | 0.76 | 0.73 | 0.67 | 0.63 | 0.69 | 0.64 | 0.69 | 0.61 | 0.57 | 0.55 | 0.53 |
| cos(closed,teacher) ru | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 0.95 | 0.90 | 0.87 | 0.80 | 0.85 | 0.79 |
| cos(closed,teacher) centered_ru | 0.80 | 0.75 | 0.75 | 0.76 | 0.75 | 0.72 | 0.69 | 0.63 | 0.64 | 0.58 | 0.67 | 0.63 | 0.58 | 0.52 | 0.49 |
| cos(closed,teacher) hi | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.97 | 0.92 | 0.91 | 0.90 | 0.93 | 0.90 |
| cos(closed,teacher) centered_hi | 0.92 | 0.71 | 0.69 | 0.68 | 0.77 | 0.75 | 0.75 | 0.73 | 0.71 | 0.67 | 0.66 | 0.57 | 0.58 | 0.56 | 0.55 |

**Δ = teacher − closed book of the same item; cosine of the English Δ with the target-language Δ** (every 2nd layer)

| Metric \ L | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Δcos EN–de same fact | 0.79 | 0.70 | 0.58 | 0.51 | 0.44 | 0.47 | 0.51 | 0.59 | 0.64 | 0.68 | 0.70 | 0.67 | 0.66 | 0.52 | 0.49 |
| Δcos EN–de diff fact, same rel | 0.76 | 0.67 | 0.55 | 0.48 | 0.42 | 0.44 | 0.49 | 0.56 | 0.59 | 0.63 | 0.62 | 0.47 | 0.32 | 0.25 | 0.24 |
| Δcos EN–de diff fact, any | 0.73 | 0.63 | 0.52 | 0.46 | 0.39 | 0.40 | 0.45 | 0.51 | 0.52 | 0.54 | 0.43 | 0.28 | 0.15 | 0.11 | 0.11 |
| Δcos EN–de EN–EN diff fact | 0.92 | 0.87 | 0.85 | 0.83 | 0.81 | 0.79 | 0.81 | 0.82 | 0.80 | 0.81 | 0.77 | 0.61 | 0.46 | 0.47 | 0.45 |
| Δcos EN–ru same fact | 0.74 | 0.67 | 0.57 | 0.49 | 0.41 | 0.43 | 0.44 | 0.50 | 0.58 | 0.65 | 0.62 | 0.62 | 0.63 | 0.53 | 0.49 |
| Δcos EN–ru diff fact, same rel | 0.74 | 0.67 | 0.56 | 0.48 | 0.40 | 0.42 | 0.44 | 0.49 | 0.57 | 0.62 | 0.57 | 0.44 | 0.28 | 0.25 | 0.23 |
| Δcos EN–ru diff fact, any | 0.70 | 0.63 | 0.54 | 0.46 | 0.37 | 0.39 | 0.41 | 0.45 | 0.50 | 0.53 | 0.42 | 0.28 | 0.14 | 0.11 | 0.11 |
| Δcos EN–ru EN–EN diff fact | 0.92 | 0.87 | 0.85 | 0.83 | 0.81 | 0.79 | 0.81 | 0.82 | 0.80 | 0.81 | 0.77 | 0.61 | 0.46 | 0.47 | 0.45 |
| Δcos EN–hi same fact | 0.64 | 0.60 | 0.53 | 0.39 | 0.33 | 0.32 | 0.29 | 0.29 | 0.39 | 0.50 | 0.48 | 0.41 | 0.44 | 0.39 | 0.35 |
| Δcos EN–hi diff fact, same rel | 0.63 | 0.59 | 0.52 | 0.37 | 0.31 | 0.30 | 0.27 | 0.27 | 0.38 | 0.48 | 0.43 | 0.29 | 0.21 | 0.20 | 0.17 |
| Δcos EN–hi diff fact, any | 0.60 | 0.56 | 0.50 | 0.35 | 0.29 | 0.28 | 0.26 | 0.26 | 0.36 | 0.44 | 0.35 | 0.21 | 0.12 | 0.10 | 0.10 |
| Δcos EN–hi EN–EN diff fact | 0.92 | 0.87 | 0.85 | 0.83 | 0.81 | 0.79 | 0.81 | 0.82 | 0.80 | 0.81 | 0.77 | 0.61 | 0.46 | 0.47 | 0.45 |

## B3 Geometry, W0 retrained (closed book vs teacher)

Status: **DONE**, 0.0 min

final prompt position, residual after each block; means over (fact, world, template) items; delta = teacher state - closed-book state of the same item; cross-language pairs share (fact, world, template index); centered = minus the mean over that language's items

**cosine(W0 closed-book state, teacher state), raw and centered** (every 2nd layer)

| Metric \ L | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cos(W0 closed,teacher) en | 1.00 | 0.97 | 0.97 | 0.97 | 0.98 | 0.97 | 0.97 | 0.97 | 0.92 | 0.89 | 0.86 | 0.82 | 0.78 | 0.86 | 0.62 |
| cos(W0 closed,teacher) centered_en | 0.65 | 0.53 | 0.51 | 0.39 | 0.37 | 0.32 | 0.22 | 0.28 | 0.45 | 0.47 | 0.56 | 0.51 | 0.50 | 0.46 | 0.46 |
| cos(W0 closed,teacher) de | 1.00 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.94 | 0.91 | 0.85 | 0.80 | 0.74 | 0.78 | 0.64 |
| cos(W0 closed,teacher) centered_de | 0.65 | 0.50 | 0.47 | 0.40 | 0.42 | 0.43 | 0.35 | 0.38 | 0.47 | 0.49 | 0.59 | 0.51 | 0.53 | 0.46 | 0.43 |
| cos(W0 closed,teacher) ru | 1.00 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.94 | 0.91 | 0.85 | 0.80 | 0.73 | 0.77 | 0.61 |
| cos(W0 closed,teacher) centered_ru | 0.60 | 0.45 | 0.45 | 0.39 | 0.41 | 0.38 | 0.31 | 0.29 | 0.42 | 0.42 | 0.54 | 0.52 | 0.55 | 0.48 | 0.45 |
| cos(W0 closed,teacher) hi | 1.00 | 0.97 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.97 | 0.94 | 0.86 | 0.83 | 0.77 | 0.83 | 0.71 |
| cos(W0 closed,teacher) centered_hi | 0.80 | 0.48 | 0.43 | 0.36 | 0.46 | 0.49 | 0.49 | 0.47 | 0.55 | 0.53 | 0.50 | 0.46 | 0.49 | 0.43 | 0.42 |

**W0Δ = W0 closed − parent closed (what writing added); target question vs English question vs teacherΔ** (every 2nd layer)

| Metric \ L | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cos(W0Δ tgt, W0Δ EN) de | 0.94 | 0.96 | 0.82 | 0.77 | 0.78 | 0.72 | 0.70 | 0.74 | 0.72 | 0.75 | 0.74 | 0.69 | 0.64 | 0.54 | 0.52 |
| cos(W0Δ tgt, teacherΔ) de | -0.05 | -0.09 | 0.02 | 0.12 | 0.19 | 0.08 | 0.05 | -0.01 | 0.22 | 0.20 | 0.29 | 0.26 | 0.34 | 0.34 | 0.38 |
| |W0Δ tgt|/|W0Δ EN| de | 1.06 | 0.92 | 0.89 | 0.83 | 0.79 | 0.70 | 0.62 | 0.71 | 0.94 | 0.95 | 0.99 | 0.94 | 1.05 | 1.20 | 1.30 |
| cos(W0Δ tgt, W0Δ EN) ru | 0.93 | 0.95 | 0.81 | 0.75 | 0.76 | 0.71 | 0.68 | 0.71 | 0.70 | 0.72 | 0.71 | 0.69 | 0.67 | 0.59 | 0.52 |
| cos(W0Δ tgt, teacherΔ) ru | -0.04 | -0.16 | -0.09 | 0.02 | 0.10 | 0.01 | -0.00 | -0.03 | 0.28 | 0.26 | 0.27 | 0.29 | 0.41 | 0.40 | 0.44 |
| |W0Δ tgt|/|W0Δ EN| ru | 1.08 | 0.96 | 0.95 | 0.86 | 0.86 | 0.75 | 0.66 | 0.74 | 0.93 | 1.00 | 1.03 | 0.99 | 1.09 | 1.23 | 1.42 |
| cos(W0Δ tgt, W0Δ EN) hi | 0.89 | 0.94 | 0.77 | 0.70 | 0.70 | 0.58 | 0.54 | 0.55 | 0.54 | 0.56 | 0.58 | 0.51 | 0.47 | 0.44 | 0.42 |
| cos(W0Δ tgt, teacherΔ) hi | -0.03 | -0.10 | -0.01 | 0.10 | 0.17 | 0.17 | 0.16 | 0.14 | 0.17 | 0.16 | 0.17 | 0.18 | 0.16 | 0.15 | 0.30 |
| |W0Δ tgt|/|W0Δ EN| hi | 1.04 | 0.92 | 0.85 | 0.79 | 0.79 | 0.67 | 0.61 | 0.63 | 0.61 | 0.72 | 0.84 | 0.81 | 0.84 | 0.92 | 1.13 |

## B4 Where plain LoRA writes (W0 retrained with the frozen recipe)

Status: **DONE**, 6.7 min

English held-out, mean of 4 states: **89.6** (recorded W0: 89.6; within 2 points: **True**). Per state: P1A 91.8, P1B 89.9, P2A 87.1, P2B 89.5.


Status: **DONE**, 0.2 min

### B4(a) Logit lens: median rank of the correct answer's first token (0 = top-1)

final prompt position, residual after block l -> final RMSNorm -> unembedding (FP32); rank 0 = top-1 of 151,936; all P1+P2 items, both worlds

**Answer's first token in the question's language** (EN questions: English form; every 2nd layer)

| Run, lang \ L | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| teacher EN | 10483 | 7792 | 6229 | 11548 | 10052 | 10912 | 5626 | 7783 | 9551 | 8394 | 387 | 3 | 1 | 0 | 0 |
| teacher DE | 1987 | 1309 | 3622 | 2331 | 833 | 630 | 4304 | 3218 | 10905 | 10125 | 4340 | 116 | 36 | 0 | 0 |
| teacher RU | 8916 | 4974 | 944 | 3562 | 3936 | 3398 | 8467 | 8527 | 8505 | 8743 | 4122 | 241 | 160 | 9 | 1 |
| teacher HI | 28646 | 25420 | 16579 | 8988 | 12765 | 6132 | 5187 | 6398 | 4191 | 9970 | 10610 | 19 | 24 | 12 | 3 |
| parent EN | 9750 | 9167 | 6232 | 12319 | 10138 | 11212 | 5975 | 6840 | 6058 | 5533 | 569 | 98 | 87 | 38 | 30 |
| parent DE | 2343 | 1554 | 3501 | 2194 | 831 | 504 | 3820 | 2497 | 8035 | 5034 | 6637 | 609 | 522 | 23 | 10 |
| parent RU | 8890 | 4841 | 1074 | 3101 | 3851 | 3657 | 9389 | 7647 | 8985 | 12685 | 9602 | 2327 | 999 | 39 | 18 |
| parent HI | 27058 | 25119 | 16368 | 9882 | 11852 | 5216 | 4123 | 6335 | 3391 | 12035 | 20402 | 67 | 102 | 25 | 7 |
| W0 EN | 10547 | 11497 | 7306 | 8907 | 7184 | 9326 | 4749 | 6271 | 4180 | 4119 | 552 | 15 | 4 | 0 | 0 |
| W0 DE | 2347 | 2822 | 2764 | 3079 | 1196 | 722 | 4818 | 3025 | 7072 | 7108 | 9848 | 1358 | 502 | 8 | 2 |
| W0 RU | 9067 | 6162 | 1307 | 3055 | 2888 | 3179 | 8639 | 7821 | 8359 | 10678 | 8454 | 4936 | 1990 | 68 | 10 |
| W0 HI | 27860 | 28192 | 14069 | 9983 | 11197 | 5820 | 5667 | 6704 | 4068 | 15280 | 27313 | 229 | 436 | 92 | 11 |

**English form of the answer's first token, for DE/RU/HI questions** (every 2nd layer)

| Run, lang \ L | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| teacher DE | 9370 | 10180 | 5455 | 9448 | 8423 | 8496 | 5413 | 5977 | 8596 | 11863 | 719 | 11 | 2 | 1 | 1 |
| teacher RU | 9235 | 8993 | 5161 | 10512 | 7736 | 10450 | 6241 | 8008 | 10640 | 9276 | 1359 | 15 | 2 | 0 | 1 |
| teacher HI | 10168 | 5731 | 5512 | 9586 | 8314 | 11155 | 6429 | 5815 | 7755 | 10273 | 1525 | 130 | 3 | 3 | 3 |
| parent DE | 9061 | 9601 | 5126 | 8484 | 7813 | 8011 | 6037 | 6340 | 7344 | 7558 | 1571 | 103 | 87 | 144 | 315 |
| parent RU | 8885 | 9687 | 5552 | 11337 | 7638 | 8770 | 6259 | 7682 | 9812 | 8558 | 1796 | 123 | 94 | 106 | 251 |
| parent HI | 10763 | 7025 | 6685 | 9229 | 7838 | 9383 | 7017 | 5907 | 6889 | 9101 | 1881 | 926 | 181 | 141 | 257 |
| W0 DE | 9512 | 9354 | 5377 | 7210 | 6308 | 8140 | 5029 | 5329 | 5374 | 5232 | 658 | 30 | 10 | 1 | 0 |
| W0 RU | 9507 | 9623 | 5430 | 9379 | 6446 | 8108 | 5828 | 6282 | 6414 | 6418 | 790 | 31 | 6 | 0 | 0 |
| W0 HI | 11741 | 8351 | 5591 | 9135 | 6907 | 8356 | 6471 | 4861 | 4717 | 5317 | 778 | 126 | 22 | 3 | 2 |

### B4(b) Zero W0's LoRA in every block > L (changed facts, held-out phrasings)

LoRA scaling set to 0 in every block with index > L (0-based); nothing zeroed = W0 (recorded Phase 1 W0 and en_acc_heldout here), all zeroed = the parent (B0 closed rows); changed facts, held-out phrasings

| L (LoRA kept in blocks 0..L) | EN closed, paired | RU question → EN answer, paired | RU closed, paired | HI closed, paired |
|---|---|---|---|---|
| 7 | 31.9 [27.8, 36.1] | 16.2 [13.1, 19.5] | 6.5 [4.5, 8.5] | 0.1 [0.0, 0.4] |
| 11 | 38.5 [34.4, 42.6] | 20.0 [16.5, 23.6] | 9.2 [6.8, 11.8] | 0.5 [0.0, 1.1] |
| 14 | 43.2 [39.1, 47.6] | 24.8 [20.9, 28.9] | 10.1 [7.5, 12.9] | 0.4 [0.0, 1.0] |
| 17 | 46.5 [42.2, 50.9] | 28.1 [24.0, 32.6] | 9.5 [6.9, 12.5] | 0.8 [0.1, 1.6] |
| 20 | 52.1 [47.9, 56.4] | 35.0 [30.6, 39.6] | 10.0 [7.2, 13.1] | 0.9 [0.2, 1.8] |
| 23 | 73.2 [69.5, 76.9] | 49.6 [44.8, 54.9] | 12.4 [9.4, 15.8] | 3.1 [1.9, 4.6] |

### B4(c) Per-layer LoRA update norms

||scaling * B A||_F x100 and ||dW||_F / ||W||_F x1000, mean over the 4 states

| ‖ΔW‖/‖W‖×1000 \ block | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| down_proj | 7.02 | 8.05 | 7.80 | 7.25 | 5.11 | 4.41 | 4.34 | 4.67 | 4.11 | 4.98 | 4.69 | 4.84 | 4.04 | 3.94 | 3.87 |
| gate_proj | 12.18 | 15.24 | 14.17 | 18.58 | 11.71 | 9.42 | 8.36 | 8.59 | 8.15 | 8.88 | 10.23 | 12.92 | 17.09 | 10.76 | 8.77 |
| k_proj | 5.24 | 7.22 | 8.69 | 8.53 | 7.46 | 7.09 | 6.01 | 7.47 | 7.82 | 7.52 | 12.10 | 13.61 | 14.74 | 20.86 | 15.55 |
| o_proj | 14.93 | 13.50 | 11.07 | 11.57 | 8.67 | 7.40 | 7.67 | 8.11 | 7.46 | 7.65 | 8.44 | 10.53 | 7.67 | 8.52 | 7.74 |
| q_proj | 5.88 | 9.19 | 8.71 | 9.64 | 7.20 | 7.40 | 7.69 | 8.05 | 8.45 | 8.45 | 12.01 | 12.78 | 11.66 | 14.87 | 12.81 |
| up_proj | 13.81 | 14.16 | 13.38 | 12.72 | 9.81 | 7.66 | 7.90 | 7.93 | 7.53 | 8.53 | 9.10 | 9.35 | 10.16 | 8.88 | 7.82 |
| v_proj | 16.06 | 13.04 | 10.36 | 10.50 | 9.02 | 6.42 | 7.96 | 7.47 | 8.02 | 9.19 | 6.43 | 8.89 | 6.48 | 5.37 | 5.26 |

(every 2nd block shown; all blocks in dossier_b.json)

## B5 Structural probe: W0 recipe with LoRA only on blocks 0..t*(EN). Diagnostic, not a method result

Status: **DONE**, 7.1 min

t*(EN) = 23 (full set); LoRA blocks 0..23. English held-out mean 86.7 (UNDERLEARNED if < 80: **False**). Per state: P1A 91.9, P1B 87.1, P2A 81.5, P2B 86.2.

B5 (shallow LoRA): closed book, supplied fact and question → English answer (changed facts, P1+P2, %):

| Lang | Closed A | Closed B | Closed paired | Supplied paired | Question → EN answer, paired | Gap beyond the evaluation's own loss (EN − target), 95% CI |
|---|---|---|---|---|---|---|
| EN | 87.4 | 87.0 | 78.9 | 92.5 | – | – |
| DE | 39.9 | 40.8 | 17.5 | 84.6 | – | 53.5 [48.5, 58.5] |
| RU | 32.0 | 37.9 | 12.9 | 72.9 | 45.5 | 46.4 [41.1, 51.5] |
| HI | 17.0 | 16.6 | 3.5 | 73.4 | 22.8 | 56.2 [51.1, 61.1] |

Perplexity ratio vs the parent, max over states: EN ×1.040, DE ×1.056, RU ×1.035, HI ×1.048.

## A6 support: W2 retrained (frozen recipe), English held-out

Status: **DONE**, 4.1 min

Mean 86.1 (recorded 86.1); per state: P1A 94.8, P1B 87.2, P2A 75.4, P2B 87.1.

## B6 Extra languages on the parent (es, fr, zh, ja, ar, ko)

Status **DONE**, 5.3 min. Asset validation errors: 0. Qualified = teacher item accuracy ≥ 90% in each world.

| Lang | Teacher, all facts | Teacher, changed paired | Teacher world A / B items | Parent closed book, all | Qualified |
|---|---|---|---|---|---|
| es | 89.5 [87.9, 91.1] | 76.1 [72.2, 79.8] | 89.4 / 89.6 | 8.1 [6.8, 9.4] | False |
| fr | 91.2 [89.7, 92.6] | 84.6 [81.2, 87.8] | 90.4 / 90.5 | 8.2 [7.0, 9.6] | True |
| zh | 97.7 [96.8, 98.6] | 96.6 [94.9, 98.2] | 98.4 / 98.5 | 9.0 [7.5, 10.4] | True |
| ja | 68.2 [65.7, 70.6] | 52.2 [48.1, 56.5] | 65.2 / 65.5 | 8.3 [7.0, 9.5] | False |
| ar | 62.3 [60.2, 64.6] | 46.2 [42.1, 50.4] | 60.8 / 60.4 | 8.7 [7.2, 10.3] | False |
| ko | 53.7 [51.2, 56.2] | 37.4 [33.1, 41.9] | 46.5 / 47.3 | 9.4 [7.9, 10.8] | False |

Templates used (instruction; first held-out question per relation):

| Lang | Source | Instruction | hq_country, first held-out question |
|---|---|---|---|
| es | NLLB-200-distilled-600M, this run | Responda con sólo la respuesta, en una o dos palabras. | Nombre del país en el que se encuentra la sede de {E}. |
| fr | data/templates_fr.json (Phase 1 build) | Répondez avec seulement la réponse, en un ou deux mots. | Nommez le pays qui accueille le siège de {E}. |
| zh | data/templates_zh.json (Phase 1 build) | 回答只用一个或两个单词的答案. | 举个{E}总部所在的国家名称. |
| ja | NLLB-200-distilled-600M, this run | 答えを"か2つの言葉で | {E} の 本部 を 収容 する 国 を 挙げてください. |
| ar | data/templates_ar.json (Phase 1 build) | أجيب فقط بالجواب، بكلمة أو كلمتين. | اسم الدولة التي تستضيف المقر الرئيسي لـ {E}. |
| ko | NLLB-200-distilled-600M, this run | 한두 단어로 대답해 주세요. | {E}의 본사를 주최하는 국가를 명명하십시오. |
