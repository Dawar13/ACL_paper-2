# Evidence dossier, Part A (documents): data, recipes, provenance, code map, local artefacts

Code paths are relative to the repo root `C:/Users/djtde/Downloads/write-once-acl27/repo/write-once/`; output paths to
`C:/Users/djtde/Downloads/write-once-acl27/`; `R/` = `xl_out/phase1_final/x/runs/xl_v2/`; "Log" = `reports/DECISIONS_LOG.md`.
"(inferred)" = derived, not read. "My count/check" = a read-only laptop script over the files named. Accuracies are percentages.

## A1 Data
### A1.1 Subjects are synthetic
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

### A1.2 How subject names are written per language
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

### A1.3 The six relations (canonical label = first entry of `data/labels.json`, via `Assets.canonical`)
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

### A1.4 Worlds A and B (`xl/data.py:96-124`; lines 125-133 write the rows)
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

### A1.5 Split sizes (`xl/config.py:18-20`; `data/splits_manifest.json`, seed 270128)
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

### A1.6 Items per evaluation condition on P1+P2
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

## A4 Recipes
### A4.1 Shared LoRA writer settings (W0 and every Step B arm)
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

### A4.2 Writer arms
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

### A4.3 Readers R0-R5 (`xl/reader.py`, `xl/decisive.py`); writers frozen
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

### A4.4 Step A, oracle patch test (inference only; `xl/phase1b.py`, `scripts/xl_phase1b.py`)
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

## A8 Provenance (templates, labels, parent accuracy)
### A8.1 Question templates and labels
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

### A8.2 Gear 0b Russian phrasing repair (held-out phrasings only; training phrasings unchanged)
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

### A8.3 Recorded parent (Qwen2.5-1.5B-Instruct, no writer) accuracy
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

## A9 Code map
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

## A10 Saved locally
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

## A11 Instances on the account (read-only; nothing changed)
Snapshot from `jl list --json` and `jl gpus` at 2026-12-29 11:56:18 UTC, after this job's VM 637585 was deleted (03:44:31 UTC).

| ID | Name | Status | GPU | Type | Region | Storage | Created | ₹/hr (list) | Cost so far | Created by this job |
|---|---|---|---|---|---|---|---|---|---|---|
| 639460 | paperb-phase1 | Running | 1x H200 | on-demand VM | IN2 | 200 GB | about 11:28 UTC on 29 Dec (inferred: runtime 0h 28m 08s at snapshot; `jl` reports no creation time) | 434.97 | ₹205.17 | no |

Instances 637376 and 637375 (Running when Phase 1 finished) are no longer listed. The job's guard log shows the account list at 03:44 UTC with only 637585 (Destroying); the full list at the start of the job was not recorded.

## Not verified
- Who wrote `data/templates_ru_candidates_g0b.json` and the manual corrections in `fix_templates.py` / `PREFERRED`; no native-speaker check is recorded.
- Which SDPA kernel ran W0 training (`train_writer` sets none) and evaluation on the H200; `cost.csv` names no GPU (H200 comes from the Log and `xl/modeling.py:62`).
- Why every local `recipes.json` is `{}` while Log:231 states its content.
- The exact OPUS-100 sentences and reader batches drawn per step (reproducible from the seeds; not regenerated here).
- `R/BIG_SHA256.txt` predates the reader-method rerun and Phase 1b, so it does not list their checkpoints; their sizes are unknown.
