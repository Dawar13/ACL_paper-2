# Write Once, Read in Any Language: full Phase 1 summary

Status on 27 Dec 2026: **Phase 1 ended RED (G1a: fix writing first).** The GPU VM (Jarvis instance 633680, 1x H200) is paused. Its disk, with the healed memories, worlds and adapters, is kept and still billed for storage. This file records everything done so far: preparation, the GPU run, results, problems, deviations from the plan, and options for what to do next.

Related files:
- `reports/PHASE1_DECISION.md`: the decision with every gate number.
- `reports/runlog.md`: every command, git hash and duration from the GPU run.
- `reports/gate1.md`, `reports/gate2.md`: full tables with confidence intervals.
- `../../phase1_out/`: everything copied off the VM (results per fact, logs, adapters).
- `IMPLEMENTATION_PLAN.md`, `DECISION_LOG.md` in the project folder: the plan and earlier decisions.

---

## 1. Outcome in brief

| Question | Answer from this run |
|---|---|
| Can we write facts into memory and read them back in English? | On 400 dev facts, yes (97.2%). On the 2,000 eval facts, only 66.5%, and the write damages the model badly. |
| Is there a cross-lingual gap (G1c)? | The numbers show a huge gap (de 14.9%, ru 14.7%, hi 9.3% from memory, against 95-100% in-context ceilings), but it is confounded by write damage, so it is **not established**. |
| Does our method close it (Gate 2)? | No gain from any interface, but the adapters were trained on damaged memories, so this is **not a test of the idea**. |
| Is the idea dead? | No. The plan's RED rule for a G1a failure is "fix writing first", not "stop". The stop condition (no gap, G1c fails) was not reached in a valid way. |

The key finding is that **SMF writing, as configured, destroys the memory's general function at eval scale.** With the 2,000 eval facts written, FLORES perplexity rose from 36 to about 14,900 in English and to 200,000-560,000 in German, Russian and Hindi. Answering a question with the fact stated in the prompt fell from 100% to 62% in English.

---

## 2. Setup

- Model: Qwen2.5-0.5B-Instruct (bf16 backbone).
- Memory: product-key memory, n_sub 256 (65,536 rows per layer), top-k 32, key size 128, fp32. It runs in parallel to the MLP at layers 8, 12 and 16.
- Healing: the memory core is trained on multilingual Wikipedia text, 3,000 steps.
- Writing: Sparse Memory Finetuning (SMF). Rows are chosen by TF-IDF against background-text access counts and updated with row-sparse Adam.
- Worlds A and B: two conflicting versions of the same facts, about half of which change. They are stored as row differences and checksummed with SHA-256.
- Interfaces: per-language low-rank query and output adapters (rank 16, 1,500 steps, batch 16, lr 1e-3), trained on calibration worlds only.
- Metrics:
  - Closed-set accuracy (rank the candidate answers).
  - Paired counterfactual accuracy (PCA): the share of changed facts answered correctly under both worlds.
  - Stability: unchanged facts correct under both worlds.
  - Entity-clustered bootstrap, 2,000 resamples.

---

## 3. Laptop preparation (done before the GPU)

### 3.1 Data

| Item | Result |
|---|---|
| Facts (`data/facts.jsonl`, sha256 `307db5da…`) | 15,200 facts. Eval: 2,000 (500 entities x 4 relations; 1,016 change between A and B). Dev: 400 (100 entities). Calibration: 8 pairs x 1,600 (400 entities). No entity overlap between splits. Pairs #0-3 are identical to a 4-pair run; #4-7 are reserved for the YELLOW tuning round. |
| Answer pools | Countries 16, cities 16, sports 8, colours 8, animals 8, years 70 (most relations pick among 8 or 16 candidates). |
| Answer labels (`data/labels.json`), 7 languages | QID problems 0, missing 0, duplicates 0. Wikidata "mul" fallback used for Latin-script languages only. 20 everyday first labels chosen (11 from Wikidata aliases, 9 added by hand, listed in `data/labels_meta.json` for a native-speaker check). |
| Question templates | NLLB-200 translation with a chrF >= 45 back-translation filter, 4 beam candidates, and code-like name placeholders (NLLB transliterated real-looking names). Kept: de 28/30, fr 28, ru 29, hi 30, ar 27, zh 25; every relation has at least 2 per language. |
| Manual template fixes | 36 (13 de, 16 ru, 7 hi) in `wo/data/fix_templates.py`. Among them, the Hindi word for "mascot" had been translated into an obscene word, and one Russian question reversed who sponsors whom. |
| Text | Wikipedia (20231101) via the Hugging Face datasets server: heal 30,002 lines, background 19,999, held-out 2,100, balanced across 7 languages. 0 shared articles, 0 duplicates, 0 eval-entity mentions (independently checked). |
| Out-of-domain text | FLORES-200 devtest (en, de, ru, hi), used for perplexity checks. |

### 3.2 Bugs fixed before the run

| Bug | Effect if left |
|---|---|
| Text files opened without UTF-8 (26 calls) | Crashes on Hindi, Russian and Chinese text on Windows. |
| "a elephant" in mascot sentences | Ungrammatical training text. |
| Translator reloaded the 2.5 GB model on every call | Very slow translation. |
| Stale gradients could carry into the next SMF step | Wrong row updates. |
| Memory checkpoints loaded without checking all weights were present | Silent use of untrained weights. |
| SMF row counting included Qwen's built-in system prompt | About a third of write tokens were that prompt, pulling row selection towards it instead of the facts. |
| Output-alignment loss about 1e-4 | The strongest baseline's alignment term had no effect. |
| Adapters could train before eval memories were frozen and checksummed | Weakened the isolation guarantee (G2d). |
| G2c checked in one direction only | Ceiling gains would have hidden damage. |
| Closed-set scoring split large candidate sets (the 70-year pool) into several chunks | Now scored in one pass (chunk = max(16, candidates)). |

### 3.3 Additions the plan required

- `wo/train/heal.py`: held-out perplexity against the original model, and a strict check when loading the memory.
- `wo/train/write_smf.py`: 16 paraphrases per fact (fallback F1), seeds, split and pair checks.
- `wo/train/train_interfaces.py`: pairs, effect weight, normalised output alignment, per-term loss logging.
- `wo/eval/decide.py`: applies G1a-G2d exactly as written and drafts the decision.
- `wo/eval/ppl_check.py`: FLORES perplexity for the original, healed and written memory.
- `scripts/phase1_gpu.py`: one command for the whole of Phase 1.
  - Independent jobs share the GPU concurrently.
  - It resumes after a failure without redoing finished jobs.
  - The selection rule is written to the log before any result exists.
  - Eval-world checksums are taken at write time and re-checked.
- `scripts/gpu_bootstrap.sh`: VM setup (Python 3.12 via uv, torch 2.11 for CUDA 12.8, data checksums, tests).

Checks passed before the GPU: 10 unit tests, the original smoke test, a full dry run of the GPU pipeline on a tiny model (93 of 93 jobs, YELLOW round included), and an extract test of the archive.

### 3.4 Changes to the agreed method (applied to every method; need team agreement)

1. SMF counts memory accesses from the question tokens onwards, not over Qwen's system prompt.
2. The output-alignment loss is divided by the mean square of the English output (`--outalign_norm raw` restores the original).

---

## 4. GPU run timeline (27 Dec, UTC)

| Time | Event |
|---|---|
| 09:57 | VM up. Setup fix: system Python 3.10 could not install the tested versions; switched to Python 3.12 via uv. |
| 10:04 | Run 1 starts (git `484339b`). |
| 10:04-10:11 | Heal, 7.1 min. Loss 2.647 -> 2.425. |
| 10:12-11:00 | Step 1.3 grid (old write prompt). Main grid best 57.9%; F1 (16 paraphrases) best 75.5%; F2 (top-k 64) best 87.0%, chosen. |
| 11:01-11:40 | Eval and calibration worlds written with the old prompt. Later discarded (see 11:55). |
| ~11:45 | Founder decisions 1-5 (section 5). |
| 11:55 | Run 2 starts (git `e3c2b5e`). Old-prompt worlds moved to `runs/invalid_oldprompt/`. Heal and ceilings kept. |
| 11:55-12:19 | Heal checks (a) and (b); step 1.3 v2 grid. All settings pass. Chosen: main memory, t 1000, lr 3e-2, 8 epochs, 16 paraphrases. Step 1.3 used 74 of 90 GPU-minutes. |
| 12:19-12:59 | Eval worlds (40 min) and 8 calibration worlds written. Eval checksums logged at 12:59:39. |
| 13:04 | Controller swapped to a faster job order. The old controller's jobs kept running, so jobs were duplicated, GPU memory ran out, and 6 jobs failed. About 8 min lost. |
| 13:07 | Clean restart (git `fce0b2d`), at most 10 jobs at once. |
| 13:33:50 | All verdict jobs finish with no failures. Decision draft: RED. |
| 13:34 | Results copied to the laptop; VM paused automatically. |

GPU time: about **3.6 GPU-hours** (cap 5). Wasted: about 40 min of old-prompt world writes and about 8 min from the job-duplication incident.

---

## 5. Founder decisions during the run (logged in `reports/runlog.md` before any new result)

1. **Heal check is one-sided.** Lower perplexity is fine; more than 2% higher is not. It counts as passed only if (a) held-out and heal text share no documents and (b) FLORES perplexity in en, de, ru and hi is at most 2% above the original model. No re-heal.
2. **Write prompts equal eval prompts.** Q/A writes use `build_prompt_ids(tok, q, "Answer with only the answer, in one or two words.")`. A test checks the token ids match the English eval prompt.
3. **Fallback order:**
   - push epochs (12-16), lr (5e-2, 1e-1) and rows (t 2,000-4,000), keeping 16 paraphrases;
   - then top-k 64;
   - then layers 12, 16, 20 as a last resort;
   - step 1.3 capped at 1.5 GPU-hours.
4. **Bar:** 80% English. 70-80% proceeds as a logged deviation; below 70% stops and reports.
5. **Record (not gate)** the English in-context ceiling and FLORES perplexity with the written eval memory loaded.

---

## 6. Results

### 6.1 Heal (step 1.2)

| | en | de | ru | hi |
|---|---|---|---|---|
| FLORES perplexity, original | 36.34 | 35.42 | 15.83 | 5.63 |
| FLORES perplexity, healed (main) | 31.64 (-12.9%) | 29.25 (-17.4%) | 13.99 (-11.6%) | 4.91 (-12.7%) |

- Wikipedia held-out perplexity fell 9-36% across the 7 languages.
- Overlap check: 0 shared documents, 0 identical paragraphs. The one-sided check passes.
- Memory gate values after heal: layer 8 0.27, layer 12 0.23, layer 16 0.71. Layer 16 carries most of the memory's influence.

### 6.2 Write tuning on dev (step 1.3), English accuracy / PCA, 400 facts

Old prompt (run 1, invalid after decision 2), grid t {256, 1000} x lr {1e-2, 3e-2} x epochs {4, 8}:

| Arm | Best setting | Best result |
|---|---|---|
| Main (8 paraphrases) | t 1000, lr 3e-2, 8 epochs | 57.9% / 36.2% |
| F1 (16 paraphrases) | t 1000, lr 1e-2, 8 epochs | 75.5% / 62.0% |
| F2 (top-k 64, 16 paraphrases) | t 1000, lr 3e-2, 8 epochs | 87.0% / 76.5% |

Accuracy rose steadily with more rows and more epochs, and failures were spread across all relations.

Fixed prompt (run 2), 16 paraphrases:

| Setting | English acc | PCA |
|---|---|---|
| main, t 1000, lr 3e-2, 8 ep (**chosen**, first in the founder's order) | 97.2% | 95.3% |
| main, t 2000, lr 5e-2, 12 ep | 97.2% | 96.7% |
| main, t 2000, lr 1e-1, 12 ep | 93.0% | 86.9% |
| main, t 4000, lr 5e-2, 12 ep | 98.5% | 96.2% |
| main, t 2000, lr 5e-2, 16 ep | 97.5% | 94.8% |
| main, t 4000, lr 1e-1, 16 ep | 96.2% | 92.5% |
| top-k 64, t 1000, lr 3e-2, 8 ep | 99.1% | 98.1% |

The prompt fix plus 16 paraphrases took the same setting from 57.9% to 97.2%.

### 6.3 Gate 1 (eval worlds, 2,000 facts)

| Lang | Memory acc | Ceiling acc | Memory / ceiling | Memory PCA | Replay gain |
|---|---|---|---|---|---|
| en | 66.5 [64.7, 68.2] | 100.0 | | 47.5 [44.3, 50.9] | |
| de | 14.9 [13.6, 16.1] | 99.7 | 14.9% | 1.6 | +0.8 [-1.0, +2.7] |
| ru | 14.7 [13.4, 15.9] | 95.2 | 15.4% | 3.1 | +0.0 [-1.3, +1.3] |
| hi | 9.3 [8.3, 10.2] | 97.0 | 9.6% | 0.8 | +1.2 [+0.2, +2.2] |

- G1a: FAIL (66.5% < 80%, PCA 47.5% < 70%; also below the 70% deviation floor).
- G1b: PASS (3 of 3).
- G1c: PASS as computed (3 of 3), but **not valid**. The ceilings were measured with the unwritten memory, while the memory reads use the damaged written memory.
- G1d: LOW. Replaying English routing at the last prompt position recovers nothing. This can't rule out problems at the entity tokens.
- English stability (unchanged facts correct under both worlds): only 48.7%.

### 6.4 Gate 2

| Method | de PCA | ru PCA | hi PCA | de stab. | ru stab. | hi stab. |
|---|---|---|---|---|---|---|
| vanilla | 1.6 | 3.1 | 0.8 | 8.8 | 8.1 | 3.5 |
| combined | 0.3 | 0.7 | 0.2 | 3.5 | 3.8 | 6.3 |
| paired_effect | 0.9 | 0.6 | 0.6 | 1.9 | 3.8 | 3.6 |

- G2a: FAIL (0/3).
- G2b: FAIL (0/3; de +0.6 [-0.1, +1.3], ru -0.1, hi +0.4).
- G2c: FAIL for ru (ceiling 95.2 -> 88.8 with adapters); de -0.3, hi +1.1.
- G2d: PASS. Checksums were constant, every eval read the checksummed files, and no adapter saw eval entities.
- Mean training losses:
  - paired_effect: answer 6.52, effect 1.60, stability 0.51, routing 0.054, output alignment 0.158.
  - combined: answer 5.71, routing 0.057, output alignment 0.157.

### 6.5 Cost of writing (record only), eval world A loaded

| | en | de | ru | hi |
|---|---|---|---|---|
| FLORES perplexity, healed | 31.6 | 29.3 | 14.0 | 4.9 |
| FLORES perplexity, written | 14,890 | 564,955 | 501,731 | 227,079 |

- English in-context ceiling with the written memory: 61.9% when the prompt states world A's fact (same as the memory); 50.0% with world B's fact (conflict); 56.0% overall. Base memory: 100%.
- Rows rewritten per layer (of 65,536): dev A [1,489, 2,035, 9,526]; eval A [2,338, 1,384, 14,355]; calibration #0 A [2,249, 1,924, 14,068].
- Final write loss: dev 0.75, eval 1.04, calibration 1.14 (not converged at the larger scales).

---

## 7. What went wrong and why

1. **The write setting was chosen at the wrong scale with the wrong measure.**
   - Step 1.3 picks on English accuracy over 400 dev facts. Eval writes 2,000, and the calibration worlds 1,600 each.
   - Closed-set accuracy only asks the model to rank candidate answers, so it stays high even when the model is broken for ordinary text.
   - The damage was only visible through the cost-of-writing records from decision 5.
2. **The write damage is concentrated where the memory matters most.**
   - Layer 16 has the largest gate (0.71) and had about 22% of its rows rewritten for the eval world.
   - TF-IDF selection was meant to avoid rows used by ordinary text, but at this scale and learning rate it clearly did not protect them.
3. **Gate 1's ceiling comparison assumes an undamaged memory.** The gap could be reading failure, general damage, or both. Non-English perplexity rose much more than English, so damage alone could explain much of the gap.
4. **Gate 2 trained on damaged calibration worlds.** The adapters learned to read from memories that were themselves broken, so the null result is uninformative. The Russian ceiling drop is a real warning about the adapters regardless.
5. **Operational:** about 40 min of GPU time were lost to the prompt fix arriving after world writes had started, and about 8 min to duplicated jobs during the controller swap.

---

## 8. Options for better solutions

These are options for the team; nothing below has been run.

### A. First, a cheap diagnostic (recommended before anything else; about 20-30 GPU-minutes, no new writes)

The dev worlds from run 2 (400 facts, 97.2% English) are still on the VM disk. On them, measure:
- de, ru and hi memory accuracy;
- the in-context ceiling with the written dev memory loaded, in all four languages;
- FLORES perplexity with the written dev memory loaded.

This answers the central question directly: **when the write is good, is there a cross-lingual gap?**
- If perplexity is near normal and de/ru/hi reads are still far below the ceiling, the gap is real and Phase 1's premise holds; only scaling the write is broken.
- If the dev write is also damaging, the write method itself needs work before any gate means anything.

### B. Make SMF writing safe at scale

1. **Damage-aware selection.** Add damage limits to step 1.3, for example FLORES perplexity at most 10% above the healed memory and in-context ceiling drop at most 2 points per language. The founder sets the thresholds.
2. **Select at eval scale.** Build a new 2,000-fact dev split from new entities on the laptop (no overlap with eval or calibration).
3. **Gentler writes:**
   - lower learning rates (3e-3, 1e-3) with more epochs;
   - fewer rows per step (t 250-500);
   - a trust region: cap how far a row may move from its healed value, or add an L2 pull towards it;
   - exclude rows that background text uses heavily;
   - mix background text into the write batches with a KL term against the healed memory.
4. **Change where facts go:**
   - write only to layers 8 and 12, which have smaller gates;
   - or reserve a block of fresh rows that background text never routes to, as dedicated fact storage. This is a bigger design change.

### C. Fix the gate design so damage cannot confound it

- G1c should compare memory accuracy with the ceiling measured under the same written memory, per language.
- Add a damage check to Gate 1: perplexity and ceiling under the written memory.
- Train and evaluate Gate 2 only on worlds that pass the damage check.

### D. Method questions to keep open

- The paired_effect adapters lowered the Russian ceiling by 6.5 points. Rank 16 output adapters may need a stability term on in-context answering, or a smaller output-adapter scale.
- The answer loss stayed high in training (mean 6.5 for paired_effect, 5.7 for combined). Once writes are clean, check whether the adapters fit the calibration facts at all before reading eval results.

Rough cost of a full retry:
- the A diagnostic: about 0.5 GPU-hours;
- the B write grid with damage measures at eval scale: 1-1.5 GPU-hours;
- the gates rerun: about 1.5 GPU-hours.

Total about 3-3.5 GPU-hours.

---

## 9. Open items

For the team:
- Agree or reject the two method changes in section 3.4.
- Decide the damage thresholds and which of options A-D to pursue.
- Decide whether the VM disk is kept (needed for option A; storage is billed while paused) or the instance destroyed (deletes the healed memories and worlds).

Language checks:
- A native speaker should check the 36 German, Russian and Hindi template corrections (`data/templates_*_report.json`) and the 9 hand-added labels (`data/labels_meta.json`).
- The French, Arabic and Chinese templates passed the automatic filter but have not been checked by eye. They are needed in Phase 2.

Not run in Phase 1 (deferred):
- The three ladder interface methods (align2, writeread, paired).
- The YELLOW tuning round.
- The optional English-only LoRA write comparison in step 1.5.

---

## 10. Where things are

| What | Where |
|---|---|
| Code | `repo/write-once` (git). Laptop commits: `d9fbe0f` (tag `phase1-start`), `b0d2657`, `d2d6c56`, `5ee3178`, `752d264` (results). The VM copy is at `fce0b2d` plus the results. |
| Results copied from the VM | `phase1_out/` (per-fact results, all job logs, adapters, run log) |
| Decision and reports | `repo/write-once/reports/` |
| VM disk (paused) | `~/write-once-acl27/repo/write-once/runs/`: healed memories (main, top-k 64), dev grid worlds, eval and calibration worlds, invalid old-prompt worlds, adapters |
| Eval world checksums | `eval_A.pt` `e7cc645e…`, `eval_B.pt` `19f9448a…` |
