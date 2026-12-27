# Implementation plan — three phases

Rule for the whole project: **never look at evaluation facts while building interfaces.** Evaluation facts are written into memory, frozen, checksummed, and only ever *read*.

Clock: hours below are wall-clock for a coding agent + one H200. GPU-hour caps are hard limits.
Hard deadline: ARR submission **4 Jan 2027 AoE** (= 5 Jan 17:29 IST). Latest checkpoints:
- Phase 1 decision: **28 Dec, 23:59 IST**
- Phase 2 complete: **31 Dec, 23:59 IST**
- Phase 3 experiments frozen: **2 Jan, 23:59 IST**; paper complete **4 Jan, 12:00 IST**; submit with ≥ 12 h buffer.
Admin in parallel today: service-contributor registration (cut-off 28 Dec AoE), OpenReview profiles with ORCID for all authors.

---

## PHASE 1 — Set up the repo, then get a sufficient GO / NO-GO signal (≤ 5 GPU-hours, ~14–18 h wall-clock)

Goal: with the least compute, show three things with real numbers:
(1) the problem exists and is big, (2) we know where it breaks, (3) our method already beats vanilla SMF by a large margin **and** the strongest matched baseline by a clear margin.

### Step 1.0 — Repository setup (≈ 1 h, CPU)
Start from `repo/write-once/` in this package.

```
write-once/
  README.md                  how to run everything
  requirements.txt           torch, transformers>=4.45, sacrebleu, pyyaml, pytest
  configs/phase1.yaml        all Phase-1 settings in one place
  wo/data/make_facts.py      invented entities, paired worlds A/B, English paraphrases, splits
  wo/data/fetch_labels.py    answer labels in every language from Wikidata QIDs (+ QID sanity check)
  wo/data/translate_templates.py  NLLB translation of question templates, placeholder + back-translation checks
  wo/model/memory_layer.py   product-key memory + per-language query/output adapters + routing override
  wo/model/retrofit.py       attach memory in parallel to MLPs of chosen layers
  wo/train/heal.py           warm up memory on multilingual text; background slot counts
  wo/train/smf.py            TF-IDF / KL slot selection, row masks
  wo/train/write_smf.py      write a world (A or B) of facts with SMF; save row diffs
  wo/train/train_interfaces.py  adapters: align2 / writeread / combined / paired / paired_effect (+ shared, key/value scope)
  wo/train/losses.py         answer log-prob, effect matching, stability, locality
  wo/eval/evaluate.py        closed-set + generation scoring; memory / ceiling / routing-replay conditions
  wo/eval/run_eval.py        CLI over languages and conditions
  wo/eval/interventions.py   routing replay, row reversion, retrieval mass
  wo/eval/metrics.py         normalisation, accuracy, PCA, stability, entity-clustered bootstrap
  wo/eval/summarize.py       tables + CIs + Gate-2 paired differences
  wo/utils/snapshot.py       checksums, world diffs, load/capture worlds, revert rows
  tests/test_core.py         unit tests (CPU, seconds)
  scripts/smoke_test.py      end-to-end run on a tiny random model (CPU, minutes)
  scripts/phase1.sh          the exact Phase-1 command sequence
  results/ reports/ runs/    outputs (git-ignored except reports/)
```
Actions:
1. `pip install -r requirements.txt`; `python -m pytest -q tests/` (must pass); `python scripts/smoke_test.py` (must print `SMOKE TEST OK`).
2. Put the repo under git; tag `phase1-start`. Log every run's command, git hash, seed and GPU time to `reports/runlog.md`.
3. Fix seeds (`--seed 0`) everywhere; save every config next to its outputs.

### Step 1.1 — Data (≈ 1.5 h, CPU + small GPU for translation)
1. `python -m wo.data.make_facts --out data --n_eval_entities 500 --rels_per_entity 4 --n_calib_entities 400 --calib_pairs 4 --n_dev_entities 100`
   → 2,000 eval facts (≈ 1,000 changed between worlds), 4 calibration world-pairs, a dev split.
2. `python -m wo.data.fetch_labels --pools data/pools.json --langs en,de,fr,ru,hi,ar,zh --out data/labels.json`
   Must print `QID problems=0` and `missing labels=0`. Fix any QID that fails the English check.
3. `python -m wo.data.translate_templates --templates data/templates_en.json --langs de,ru,hi,fr,ar,zh --out data`
   Every relation must keep ≥ 2 question templates per language after the chrF filter.
4. Build heal text and background text: language-balanced (en, de, fr, ru, hi, ar, zh) public text, e.g. Wikipedia / FineWeb-2 samples, ~30k lines heal + ~20k lines background, **disjoint**. Save as `data/heal_text.jsonl`, `data/background_text.jsonl` (`{"text": ...}`).

### Step 1.2 — Retrofit + heal (≤ 0.75 GPU-h)
`python -m wo.train.heal --model Qwen/Qwen2.5-0.5B-Instruct --layers 8,12,16 --n_sub 256 --topk 32 --text data/heal_text.jsonl --background data/background_text.jsonl --steps 3000 --out runs/healed`
Checks: heal loss decreases; English and Hindi perplexity on held-out text within 2% of the original model; background counts saved.

### Step 1.3 — Tune SMF writing on the DEV split until English ≥ 80% (≤ 0.75 GPU-h)
Grid (stop at the first setting that passes): t ∈ {256, 1000}, lr ∈ {1e-2, 3e-2}, epochs ∈ {4, 8}, Q/A pairs on.
Write dev world A, evaluate English closed-set accuracy. Pick the cheapest setting with ≥ 80%. Record it in `configs/phase1.yaml`.
If no setting reaches 80%: add more paraphrases (16), raise topk to 64, or move memory to layers 12,16,20. Do not continue until English ≥ 80%.

### Step 1.4 — Write the worlds (≤ 1 GPU-h)
- Evaluation worlds: `write_smf --split eval --world A` and `--world B` → `runs/worlds/eval_A.pt`, `eval_B.pt`. **Immediately** save SHA-256 of both files to `reports/checksums.txt` with a timestamp.
- Calibration worlds: for pairs `#0..#3`, worlds A and B → `runs/worlds/calib#k_A.pt`, `calib#k_B.pt`.

### Step 1.5 — GATE 1: is the problem real? (≤ 0.5 GPU-h)
`python -m wo.eval.run_eval --langs en,de,ru,hi --conditions memory,ceiling,replay --tag vanilla --out results/gate1` (ceiling/replay may use `--limit 600`).
Optional, same step (≤ 0.25 GPU-h): English-only LoRA writes of the same facts, read in de/ru/hi (shows the problem is not SMF-specific).
`python -m wo.eval.summarize --results results/gate1 --out reports/gate1.md`

**Gate 1 passes if ALL hold:**
- G1a English accuracy (mean of worlds A, B) ≥ 80% and English PCA ≥ 70%.
- G1b In-context ceiling ≥ 70% in ≥ 2 of {de, ru, hi} (the model can answer in that language when the fact is in context).
- G1c Memory-read accuracy ≤ 60% of the ceiling in ≥ 2 of {de, ru, hi} (a big gap exists).
- G1d (mechanism signal, not a stop condition) Routing replay recovers ≥ 10 points in ≥ 1 language. If it recovers little, the bottleneck is interpretation (value side) — still covered by our output adapters; note it.

### Step 1.6 — GATE 2: does our method work, and is it new? (≤ 1.5 GPU-h)
Train five matched interfaces for {de, ru, hi} on calibration worlds only (same steps, rank, data):
`align2`, `writeread`, `combined`, `paired`, `paired_effect`
`python -m wo.train.train_interfaces --langs de,ru,hi --method <m> --steps 1500 --out runs/adapters/<m>.pt`
Evaluate each on the frozen evaluation worlds:
`python -m wo.eval.run_eval --langs de,ru,hi --conditions memory --adapters runs/adapters/<m>.pt --tag <m> --out results/gate2`
Also run `--conditions ceiling` for `paired_effect` (does the adapter hurt language competence?).
`python -m wo.eval.summarize --results results/gate1,results/gate2 --out reports/gate2.md --gate2 --baseline combined --method paired_effect`
Verify checksums of `eval_A.pt`, `eval_B.pt` are unchanged.

**Gate 2 passes if ALL hold:**
- G2a `paired_effect` PCA ≥ vanilla PCA + 20 points in ≥ 2 languages.
- G2b `paired_effect` − `combined` ≥ +8 points PCA, entity-clustered 95% CI above 0, in ≥ 2 languages.
- G2c Ceiling with adapters within 2 points of ceiling without adapters.
- G2d Isolation verified (checksums identical; adapters trained only on calib entities).

### Phase 1 decision (write `reports/PHASE1_DECISION.md` with all numbers)
- **GREEN** (G1 + G2 pass): go to Phase 2.
- **YELLOW** (G1 pass, G2a pass, G2b between +3 and +8): one tuning round (effect weight 0.5/2, rank 32, steps 3000, K=8 calibration pairs; ≤ 1 GPU-h). If still < +8: continue with the **fallback framing** (discovery + diagnosis + retrospective access via the best interface; no "new objective" claim).
- **RED**: G1a fails after tuning → fix writing first. G1c fails (no gap) → stop this paper.

---

## PHASE 2 — Make it big: full languages, full baselines, seeds, scale (≤ 9 GPU-hours, ~40–50 h wall-clock)

Only after GREEN (or YELLOW with fallback framing).

### Step 2.1 — Languages and the strict retrospective protocol (≤ 1.5 GPU-h)
- Read languages: de, fr, ru, hi, ar, zh (+ sw if time).
- Development languages (adapters may be tuned here): de, fr, zh. **Held-out late languages: hi, ru** — their adapters are trained only after the evaluation memories are frozen; log timestamps + checksums to prove order.
- Strong variant: re-heal with hi and ru **excluded** from heal text (memory never saw them), rewrite worlds, repeat the hi/ru experiment.

### Step 2.2 — Full matched baseline table (≤ 2.5 GPU-h)
All on the same facts, same adapter capacity, same steps:
1. English-only LoRA (writes facts into LoRA instead of memory)
2. Vanilla SMF (TF-IDF) and vanilla SMF (KL selection)
3. Shared single interface (`--shared`)
4. Key-only (`--scope key`), value-only (`--scope value`)
5. Two-sided alignment (`align2`, LRP2-style)
6. Routing alignment + two-sided (`align2` with routing weight 1)
7. Ordinary write-read supervision (`writeread`)
8. **Combined** (routing + two-sided + write-read) — strongest matched baseline
9. Paired answer only (`paired`)
10. **Ours** (`paired_effect`)
11. Translate-test: NLLB translates the question to English, English reader answers, NLLB translates back (no replay, strong practical competitor)
12. Multilingual replay upper bound: write every fact in every language

### Step 2.3 — Harder conditions (≤ 1 GPU-h)
- Shared Latin entity spelling (main) vs transliterated names (ru Cyrillic, hi Devanagari) with an identity alias line given equally to all methods.
- Held-out question paraphrases (`--question_set questions_heldout`).
- Free-form generation scoring (`--generation`) in addition to closed-set.

### Step 2.4 — Seeds and scaling (≤ 2 GPU-h)
- 3 independent memory seeds (new facts + new calibration worlds) for the main comparison (ours vs combined vs vanilla).
- Fact-count scaling: 500 / 2,000 / 8,000 evaluation facts with the **same** adapters (does one reader keep working as memory grows?).

### Step 2.5 — 1.5B replication of the flagship (≤ 1.5 GPU-h)
Qwen2.5-1.5B-Instruct: heal, write eval worlds, train hi/ru adapters late (ours vs combined vs vanilla), evaluate.

### Step 2.6 — Real-data check (≤ 0.5 GPU-h)
BMIKE-53 / MzsRE subset: write counterfactual edits in English with SMF; read in available target languages; ours vs vanilla vs combined. MEMIT/SLEA on this subset only if implementation time permits.

Phase 2 output: `reports/PHASE2.md` with the main table, CIs, scaling curve, 1.5B result.

---

## PHASE 3 — Prove why it works, robustness, figures, paper (≤ 4 GPU-hours + writing)

### Step 3.1 — Mechanism (Experiment 2 full) (≤ 1 GPU-h)
- 2×2 intervention matrix: routing {native, English replay} × output {native, learned adapter}; report accuracy recovered.
- Row reversion: revert the rows written for a fact vs the same number of random written rows; accuracy drop in English and target language.
- Retrieval mass on written rows (`retrieval_mass_on_rows`) and size of the retrieved change ‖Δr‖ per language, before vs after our adapters.
- Change in correct-answer log-probability under the A→B switch (Δ_ℓ vs Δ_en), before vs after.

### Step 3.2 — Ablations (≤ 1.5 GPU-h)
- Objective ladder: single world → paired → paired + effect → paired + effect + stability; each ± routing, ± output alignment.
- Scope: key-only / value-only / both; shared vs per-language.
- Adapter rank 4 / 16 / 64; memory layers {8,12,16} vs {12,16,20}; top-k 16/32/64; SMF rows t; calibration pairs K = 1/2/4/8; calibration facts 200/800/1,600; effect weight 0.5/1/2.

### Step 3.3 — Locality, forgetting, robustness (≤ 1 GPU-h)
- English TriviaQA/NQ subset before/after writes (forgetting vs SMF).
- Target-language competence with adapters (ceiling, held-out text perplexity).
- Unchanged-fact stability.
- Reverse direction: write in Hindi, read in English/German.
- Sequential updates: overwrite world A with world B in place, reread without retraining adapters.

### Step 3.4 — Figures and tables (CPU)
Fig 1 transfer matrix · Fig 2 accuracy vs number of facts · Fig 3 intervention bars · Fig 4 retrospective access vs adaptation data. Main table with entity-clustered 95% CIs; paired bootstrap differences; Holm correction across languages.

### Step 3.5 — Writing and submission (≈ 30 h wall-clock, start drafting during Phase 2)
Follow `PAPER_OUTLINE.md`. Required: Limitations, Ethics, reproducibility statement, ARR Responsible NLP checklist, anonymised code link, all numbers traceable to `reports/`. Final read-through against the claims→evidence map. Submit to ARR (area: Multilingualism and Cross-Lingual NLP).

---

## Compute ledger (keep updated in `reports/runlog.md`)
| Phase | Cap | Used |
|---|---|---|
| 1 | 5 | |
| 2 | 9 | |
| 3 | 4 | |
| Contingency | 1 | |
