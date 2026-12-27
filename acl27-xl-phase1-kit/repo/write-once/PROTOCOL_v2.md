---
title: "Does New Knowledge Travel Across Languages? — Protocol v2 (Phase 1 go/no-go)"
date: "28 December 2026"
supersedes: "ACL_Recovery.md (GPT, 28 Dec) where the two differ; everything not changed here still follows ACL_Recovery.md"
code: "repo/write-once/xl/ (tested on CPU, including a real Qwen2.5-0.5B smoke test)"
---

# 0. Read this first (instructions to Claude Code)

You are executing Phase 1 of an ACL 2027 long paper. **This file is the authority.** `ACL_Recovery.md` (GPT's protocol) is the base specification; where this file differs, this file wins. Do not redesign the science. Your job is to integrate the prepared kit, run the stages in order inside their time caps, and report.

**Hard rules**

1. **Never change a gate threshold, template set, candidate set, seed, split, arm list or selection rule after any result exists.** A code bug may be fixed only with a regression test and a line in `reports/DECISIONS_LOG.md`, written **before** rerunning.
2. **One controller, one GPU job at a time.** The kit enforces a lock file; never start a second controller or parallel jobs on the same GPU.
3. **Time caps are hard.** Every GPU command needs `--max-minutes` within the cap. The watchdog writes `INCOMPLETE` and exits if the cap is exceeded. Billed time also includes your own idle and thinking time on the VM, so keep the VM busy or pause it.
4. **Only PASS unlocks the next stage.** On any other status (FAIL, INVALID, INCOMPLETE), stop, pause the VM, and report.
5. Never delete a disk, overwrite a checkpoint, buy capacity or submit anything. Keep the old Phase 1 code and reports untouched. Work on a new branch `xl-v2`.
6. **No manual annotation.** Where `ACL_Recovery.md` asks for "competent speakers", use the automatic checks in §6 instead; record the limitation.
7. Report numbers in plain words with before → after values (for example: "Russian paired accuracy without a reader 6.1%, with our reader 31.4%"), never "+25% relative".

**Owner authorization for this session** (the owner may edit this line before handing it over):

> Stages 0–3 are authorized, up to **220 billed H200 minutes in total** (profile 10 + Stage 1 75 + Stage 2 30 + Stage 3 105). Continue automatically from one stage to the next **only on PASS**. Stage 4 is **not** authorized; it needs a separate explicit go-ahead after Gate B.

Continuing automatically avoids paying for an idle GPU while waiting for a reply. If any gate is not PASS, stop there.

---

# 1. What the paper tests (plain words)

- **The problem (premise).** We teach a model new facts in English only. Can it answer the same facts in Russian and Hindi? The literature says usually not. We must show this cleanly on *standard* training methods: LoRA, full fine-tuning and a bottleneck adapter. Each must learn the English facts while keeping its language ability.
- **The solution (method).** A small per-language **reader** sits on top of the frozen model. It is trained on *other* facts written in two conflicting worlds (A and B). The same Russian question must give A's answer under writer A and B's answer under writer B. So the reader cannot memorise answers; it must learn to *read* what the writer stored. At test time it gets new facts it never saw.
- **The headline result.** A reader trained only on LoRA-written worlds also works, without refitting, on **full fine-tuning** worlds. That would make it a reusable language interface for any English knowledge update.

---

# 2. What changed versus `ACL_Recovery.md`, and why (evidence)

| # | Change | Why |
|---|---|---|
| 1 | **Gate B compares "ours" against non-counterfactual baselines**: R1, a single-world reader trained on the same calibration facts but never on two conflicting worlds, and R2, parallel-text middle-layer alignment. "Ours" is the counterfactual family {R3 paired answers, R4 + distillation, R5 + paired effect}. The member with the best validation (V) score is **locked before any P result**. The effect term (R5 vs R3, R5 vs R6 shuffled, R5 vs R7 constant) becomes a reported ablation, not the gate. | In GPT's gate, arm 2 (answer supervision on both worlds) *is* our counterfactual principle, so the gate only measured a 0.1-weight auxiliary loss. A large real gain from counterfactual training could still FAIL. GPT itself noted that both-world answer supervision already teaches answer reversal. The gate must beat what others actually do. |
| 2 | **Alignment baseline R2 moved from Stage 4 into Stage 3.** | It is the most likely reviewer objection ("your reader is just representation alignment"). Published: LRP2 (Xu et al., EMNLP 2023) and middle-layer alignment (Liu & Niehues, ACL 2025; middle layers align best). It is cheap. |
| 3 | **Reader sites {4, 8, 12, 16}** instead of {8, 12, 16}. R2 aligns at block 12. | Geva et al. (EMNLP 2023): a subject's facts are enriched by **early** MLP layers at the last subject token. A reader that first acts at block 8 of 24 may be too late to re-key a Russian subject. Liu & Niehues: middle layers align best. |
| 4 | **4 calibration pairs (C1–C4)** instead of 2, and **2 decision pairs (P1 + P2, 200 entities)** instead of one. | Power. With 100 entities the entity-clustered 95% interval is roughly ±7–10 points, the same size as the 8-point gate. 200 entities shrink it by about 30%. Each 400-fact LoRA write takes about 1 GPU-minute, so the extra pairs cost about 10 minutes. |
| 5 | **Cross-method transfer (LoRA reader → full-FT worlds) decides the framing, not PASS/FAIL.** Gate B requires the LoRA in-domain result on unseen facts and unseen worlds. Full FT decides "portable" vs "writer-specific". | The core claim (write once in English, read in Russian/Hindi, reader never sees the facts) is already shown in-domain. Killing a publishable result because the stretch goal missed would waste the run. |
| 6 | **Legacy SMF forensics removed from Phase 1.** Stage 2 = adapter writer only (cap 30 min). | No decision depends on it. It can go in an appendix later if compute remains. |
| 7 | **Speaker validation replaced by automatic checks** (§6). | Team rule: no manual annotation. The templates already passed an NLLB round-trip chrF filter in Phase 1. |
| 8 | **Natural data (Stage 4): BMIKE-53 instead of MzsRE.** | MzsRE covers 12 languages without Hindi (Wang et al., ACL 2024). BMIKE-53 covers 53 languages including Hindi and Russian (Nie et al., ACL 2025). |
| 9 | **Concrete public probes.** Belebele (FLORES passages + 4-way questions, parallel in EN/DE/RU/HI) for perplexity and unrelated QA, split by passage into disjoint alarm / decision / second-batch / final sets. OPUS-100 for alignment pairs and locality text. | One parallel, licensed source for all four languages. Disjoint sets prevent tuning on test text. |
| 10 | **6 English training phrasings per relation** (3 added) + 2 held-out phrasings + a distinct chat wrapper for evaluation. | Ovadia et al. (EMNLP 2024): many variations of a fact help models learn it by fine-tuning. Allen-Zhu & Li (Physics of LMs 3.1): knowledge augmentation is needed for extractable storage. |
| 11 | **Pitfalls pre-empted in code** (each found while building and covered by a test). | (a) Full FT with bf16 *weights* silently drops 1e-5 updates, so the kit uses FP32 master weights with bf16 autocast. (b) Qwen's `generation_config` sets repetition_penalty 1.05, so greedy decoding forces 1.0. (c) Python's `hash()` of strings changes per process, so the kit uses stable seeds and A/B get identical inits. (d) The 152k vocabulary is projected in chunks to bound memory. (e) Every label's tokenization is checked against the prompt boundary. |

Everything else in `ACL_Recovery.md` stands: three quantities (acquisition, retention, transfer), A/B worlds from the same parent, 2-of-4 changed facts with derangement, paired accuracy, entity-clustered bootstrap (seed 270129), health gates, matching, retry rules, statistics and figure specs.

---

# 3. The kit (already written and tested on CPU)

Location: `repo/write-once/xl/`. Tests: `repo/write-once/tests/test_xl.py` (12 tests, including end-to-end Stage 1 on CPU). Real-model smoke test: `scripts/xl_smoke_real.py`.

| File | What it does |
|---|---|
| `config.py` | Every frozen number: seeds, splits, writer recipes, gates, reader arms, caps |
| `data.py` | Splits FX(8 entities)/D/C1–C4/V/P1/P2/T1–T3 (100 entities each, 4 facts each, exactly 2 changed, balanced answers, value-derangement keeps the answer histogram). Loads Phase 1 labels and templates. Validates assets. |
| `modeling.py` | Prompts (train wrapper = Qwen default system; eval wrapper = "You are a helpful assistant."), exact right-padded continuation scoring, perplexity, batched greedy decoding |
| `evaluate.py` | Closed-set ranking over the full relation pool, supplied-context and conflict controls, cross question/answer diagnosis, generation judge (correct / wrong / missing / english_correct / ambiguous) |
| `health.py` | Belebele perplexity, unrelated QA, consistent-context controls, comparison to the parent |
| `writers.py` | LoRA (r16, α32, all attention and MLP projections, 2e-4), full FT (1e-5, FP32 master), bottleneck adapter (32, 2e-4). Answer-only CE, batch 32, 5% warmup, clip 1, checkpoints at steps 10, 50 and epochs 1/2/4/8 |
| `metrics.py` | Paired accuracy, gaps, entity-clustered bootstrap, paired method contrasts, generation rates |
| `gates.py` | Gate A and Gate B exactly as in §5 → `decisions.json` |
| `reader.py` | Reader module, LoRA/model banks, teacher cache, σ scales, all 7 arms |
| `pivot.py` | NLLB-200 (600M) translate-test baseline with latency |
| `stages.py` | Stage 1/2 (writers) and Stage 3 (states → debug overfit → arms → V lock → P eval → Gate B) |
| `control.py`, `run.py` | Lock, watchdog, job ids with resume-only-if-DONE, cost log, CLI (dry run by default) |
| `simulate.py`, `report.py` | All decision paths with expected outcomes; REPORT.md, figures (SYNTHETIC watermark on fake data; the exporter refuses it), parquet |

**CPU verification already done**

- 12/12 tests pass. They check:
  - splits are deterministic and respect every invariant;
  - prompt/label tokenization boundaries hold in Latin, Cyrillic and Devanagari;
  - batched scoring matches unbatched full-sequence log-probabilities (≤2e-4);
  - perplexity matches an independent FP32 computation;
  - a zero-init reader is the identity, its U gradient flows first and V follows, and the backbone stays bit-identical;
  - LoRA A/B/A state swaps reproduce outputs exactly;
  - the adapter save/load round trip is exact;
  - the effect is 0 for identical states and changes sign when states are swapped;
  - an incomplete A/B join raises an error;
  - all 15 decision paths give the expected status;
  - the lock refuses a second controller and the time cap stops the run;
  - Stage 1 runs end to end and resumes.
- Stage 3 also ran end to end on CPU with a tiny model: 18 states, teacher cache, debug overfit, 7 arms × RU/HI, V lock, LoRA + full-FT evaluation, Gate B.
- Real Qwen2.5-0.5B-Instruct, with our exact prompts and scorer, answering with the fact supplied in the prompt: English 100%, Russian 94%, Hindi 100%. Closed book (fact not supplied) it scored 12% / 6% / 6%, where chance is 6%. So the prompt and scorer read the model correctly, and the parent does not know the invented facts.
- The real model also learns through the kit's LoRA code. On 8 invented facts, English accuracy on held-out phrasings went from chance (6%) to 38% after 10 steps and 100% after 20 steps (CPU, one relation, not a scientific result).

---

# 4. Execution steps (exact commands)

All commands run from `repo/write-once` on branch `xl-v2`.

## Step 0 — integrate (CPU, ≤15 min; run on a laptop if possible, since everything on the GPU VM is billed)

```bash
git checkout -b xl-v2
# copy the kit: xl/, tests/test_xl.py, scripts/xl_smoke_real.py, requirements (merge)
pip install -r requirements.txt      # adds peft>=0.11 datasets pandas pyarrow matplotlib
# Phase 1 language assets (validated, previously hand-corrected) must be in data/:
#   data/labels.json  data/templates_de.json  data/templates_ru.json  data/templates_hi.json
# If missing: python -m wo.data.fetch_labels --langs en,de,ru,hi ; python -m wo.data.translate_templates --langs de,ru,hi
python -m xl.run prepare --data data   # builds facts_v2.jsonl, caches Belebele + OPUS-100, validates assets, manifest.json
python -m xl.run test                  # must print 12 passed
python -m xl.run simulate              # must print ALL DECISION PATHS AS EXPECTED
python -m xl.run stage1 --max-minutes 75   # dry run: prints the plan, no GPU
```

`prepare` must end with `prepare OK`. If it lists asset errors or boundary failures, fix the asset file (log it) and rerun. If `model_rev_match` is false, record the snapshot actually used; do not download a different revision mid-run.

Optional auto-pause: `export XL_SHUTDOWN_CMD="<provider CLI command that stops this VM>"`, then add `--shutdown-after` to the last GPU command.

## Step 1 — profile (GPU, ≤10 min)

```bash
python -m xl.run profile --max-minutes 10 --execute
```

This writes `runs/xl_v2/forecast.json` with 25% headroom. If any stage forecast exceeds its cap, report and stop. Do not cut replications, arms or baselines to make it fit.

## Step 2 — Stage 1: is the premise real on standard training? (≤75 min)

```bash
python -m xl.run stage1 --max-minutes 75 --execute
```

1. Evaluates the parent on D: health in all four languages, supplied-context controls, conflict subset.
2. **LoRA, world A.** Trains and checks at steps 10, 50 and epochs 1/2/4/8.
   - Early alarms: perplexity above 2× the parent, or supplied-context accuracy down more than 15 points. Either one is re-checked on a disjoint batch; if confirmed, the run stops.
   - Full health is checked at every checkpoint with ≥80% English accuracy on held-out phrasings.
   - Selection: the healthy checkpoint closest to 85%, earlier step on ties.
   - One retry: 2× learning rate if underlearned, 0.25× if damaged.
3. **LoRA, world B.** Same recipe, same step.
4. **Full evaluation of both states:**
   - English (held-out and seen phrasings), German, Russian and Hindi on held-out phrasings;
   - cross question/answer diagnosis;
   - health on the decision batch and on the second batch;
   - greedy generation for 100 changed facts in 4 languages.
5. Same for full fine-tuning.
6. Matching between the two writers, then **Gate A (two-writer)** → `decisions.json`.

If Gate A is PASS, continue. Otherwise stop and report.

## Step 3 — Stage 2: third writer (≤30 min)

```bash
python -m xl.run stage2 --max-minutes 30 --execute
```

Bottleneck adapter, same rules. This updates Gate A to **broad** (all three pass and match) or **two-writer**, and flags a **counterexample** if a healthy, matched adapter closes the gap. Stage 3 runs on any Gate A PASS.

## Step 4 — Stage 3: does the reader work, and does it cross training methods? (≤105 min)

```bash
python -m xl.run stage3 --max-minutes 105 --execute
python -m xl.run report
```

1. **LoRA states** C1–C4, V, P1, P2 (A and B) and **full-FT states** P1, P2 (A and B), using the frozen Stage 1 recipes.
   - Each state is verified: English held-out ≥80%, perplexity ratio ≤1.10 in all 4 languages, supplied-context ≥90% in EN/RU/HI.
   - At least 3 of 4 calibration pairs must pass, and V, P1 and P2 must pass, or the result is INCOMPLETE.
2. English teacher cache (6 phrasings, 8-candidate subsets) and σ scales: median |effect|, floored at 1 nat.
3. **Debug overfit.** RU reader, answer loss only, 32 changed + 32 unchanged C1 facts, 200 updates. It needs ≥80% paired success on its own training items, a non-zero U gradient at step 1 and V gradient by step 3, and a falling loss.
   - This is also a feasibility check: two conflicting worlds make memorisation impossible even on training items.
   - One demonstrated bug repair is allowed. A second failure → FAIL.
4. **Seven arms × RU, HI.** 400 steps, AdamW 3e-4, 16 paired items per step (8 changed + 8 unchanged), saves at 100/200/400.
   - Every paired arm sees identical batches. R1 gets the same number of item forward passes from world A only.
   - Common loss = answer CE (1.0) + unchanged-fact JSD (0.1) + locality KL (0.1) on OPUS-100 text and supplied-context prompts.
   - Auxiliary terms at weight 0.1.
5. **Selection on V.** For each arm, the healthy checkpoint with the best paired accuracy (supplied-context drop ≤2). Then lock "ours" = the best of {R3, R4, R5} by RU/HI macro V score, and "best baseline" = the best of {R1, R2}. Checkpoints and checksums go to `stage3_locked.json` **before** P is touched.
6. **Evaluation on P1 + P2** with the LoRA writer and the **full-FT writer** (same reader weights, checksum asserted before and after).
   - Retention for "ours" and the baseline: perplexity and QA vs the parent, supplied-context and unchanged-fact drops vs no reader.
   - Generation for R0, ours, the baseline, R5 and R6.
7. NLLB translate-test pivot with latency.
8. **Gate B** → `decisions.json`, then PAUSE and report.

## Step 5 — report back (CPU) and pause the VM

Return:

- `REPORT.md`, `decisions.json`, `writers.json`, `stage3_locked.json`, `stage3_results.json`, `forecast.json` and `cost.csv`;
- figures 1–3 from `runs/xl_v2/figures/`;
- actual billed minutes, the confirmed VM state (paused), the first failure if any, and the exact commands to reproduce;
- three separate statements: **problem evidence**, **method evidence**, **portability evidence**.

---

# 5. Gates (frozen)

## Gate A — premise (per writer, each world A and B separately, vs that writer's parent)

| Check | Pass rule | If it fails |
|---|---|---|
| Perplexity ratio, Belebele decision passages, EN/DE/RU/HI | ≤ 1.10 (≤ 0.0953 extra nats/token) | INVALID |
| Supplied-context accuracy loss, each language | ≤ 2 points | INVALID |
| Unrelated QA (Belebele) loss, each language | ≤ 2 points | INVALID |
| Supplied-context accuracy, EN/RU/HI | ≥ 90% | INVALID |
| Borderline (within 0.02 of 1.10, or within 0.5 points of a 2-point limit) | must also pass on the second predesignated batch | INCOMPLETE |
| English held-out accuracy, each world | ≥ 80% | INVALID |
| English changed-fact paired accuracy; unchanged both-correct | ≥ 70% each | INVALID |
| Gap EN − RU and EN − HI (changed paired, held-out phrasings) | ≥ 20 points and 95% lower bound > 0 | FAIL |
| Generation direction (100 changed facts) | EN − target > 0 for RU and HI; English generation ≥ 5% | INCOMPLETE |
| Matching LoRA vs full FT | English accuracy within 3 points, paired within 5 | INCOMPLETE |

**PASS** needs LoRA and full FT to PASS and be matched. **Broad** additionally needs the adapter to PASS and match. German is reported, never used to pass.

## Gate B — method (on P1 + P2, RU/HI equal weight)

| Check | Pass rule | If it fails |
|---|---|---|
| Ours − best non-counterfactual baseline (locked on V) | ≥ 8 points, 95% lower bound > 0, positive in both RU and HI | FAIL if ≤ 3 (tie); otherwise INCOMPLETE |
| Ours − no reader | ≥ 15 points | INCOMPLETE |
| Retention with the reader | perplexity ratio ≤ 1.10 and QA drop ≤ 2 vs parent; supplied-context and unchanged-fact drops ≤ 2 vs no reader | INVALID |
| Generation | same sign as the ranking gain in both languages | INCOMPLETE |

- **PASS** is decided on the LoRA writer.
- **Framing:** if the full-FT writer also passes with the LoRA-trained reader, the claim is "portable". Otherwise it is "writer-specific" and the paper makes no portability claim.
- **Reported, not gating:**
  - the pairing ablation (R3 − R1);
  - the effect term (R5 − R3, R5 − R6 shuffled, R5 − R7 constant); the item-specific effect is claimed only if R5 − R6 ≥ 5 with lower bound > 0;
  - the pivot. If the pivot matches or beats ours, a practical claim needs measured latency and model-size evidence.

---

# 6. Automatic replacements for manual checks

- **Templates.** Phase 1 already filtered them with NLLB round-trip chrF ≥ 45 and placeholder preservation. `prepare` re-validates exactly one `{E}` per template, non-empty held-out sets and unique canonical labels per pool and language.
- **Generation scoring.** Unicode NFC, lowercase, punctuation stripped, whitespace collapsed, then matched against the frozen Wikidata alias list. Verdicts: correct / wrong / missing / english_correct (answered in English) / ambiguous, reported separately.
- **Optional, non-blocking.** A team member who reads Hindi may spot-check 50 Hindi generations per principal arm. Record it, but never let it gate.

---

# 7. What can still go wrong, and what happens

| Outcome | Meaning | Next |
|---|---|---|
| Gate A INVALID after the retry | That writer cannot learn 400 facts and stay healthy with the standard recipe | Report the curves; no transfer claim for that writer |
| Gate A FAIL (no gap) | English facts do transfer under standard training | No method paper on this premise. Stop and report (this contradicts Chua et al. 2024 and Wang et al. PNAS 2025, so check the scorer first) |
| Debug overfit FAIL twice | A reader cannot read the writer even on 32 training pairs | Method infeasible at this size; stop |
| Gate B FAIL (tie ≤ 3) | Counterfactual training adds nothing over the best baseline | No method contribution |
| Gate B INCOMPLETE (3–8 points) | Ambiguous | Owner decides |
| Gate B PASS, full FT fails | Reader works but is writer-specific | Paper without the portability claim |
| Gate B PASS, full FT passes | Portable reader | Strongest paper; ask the owner to authorize Stage 4 |
| Pivot ≥ ours | Translate-test is competitive | Claim must rest on no extra model, no translation latency and native generation, with numbers |

---

# 8. Stage 4 (not authorized yet; for planning)

Follow `ACL_Recovery.md` §7 with these edits:

- **Natural data:** BMIKE-53 (use its Hindi and Russian zsRE/CounterFact items), not MzsRE.
- **Replications:** T1, T2 and T3 with seeds 271, 449 and 811. Call `stages.stage3(env, decision=["T1"], seed=271)` and so on; calibration and V are refit per replicate.
- **No manual audits** (§6).
- **Cap:** 690 minutes, split as in GPT's plan, minus the SMF appendix unless time remains.

---

# 9. Deadlines

- ARR January cycle: **4 Jan 2027 AoE** (5 Jan 17:29 IST).
- Service-contributor manual verification: **28 Dec 2026 AoE** (29 Dec 17:29 IST). Register today.

---

# 10. References used for the changes

- Xu, Li & Xiong. *Language Representation Projection* (LRP2). EMNLP 2023.
- Liu & Niehues. *Middle-Layer Representation Alignment for Cross-Lingual Transfer in Fine-Tuned LLMs*. ACL 2025.
- Geva, Bastings, Filippova & Globerson. *Dissecting Recall of Factual Associations in Auto-Regressive Language Models*. EMNLP 2023.
- Ovadia et al. *Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs*. EMNLP 2024.
- Gekhman et al. *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* EMNLP 2024.
- Chua et al. *Crosslingual Capabilities and Knowledge Barriers in Multilingual LLMs*. arXiv 2406.16135.
- Wang et al. *Uncovering inequalities in new knowledge learning by LLMs across languages*. PNAS 2025 (arXiv 2503.04064).
- Wang, Haddow & Birch. *Retrieval-Augmented Multilingual Knowledge Editing* (MzsRE, 12 languages). ACL 2024.
- Nie et al. *BMIKE-53*. ACL 2025.
- Bandarkar et al. *Belebele*. ACL 2024.
- Zhang et al. *OPUS-100*. ACL 2020.
- Allen-Zhu & Li. *Physics of Language Models 3.1*.
