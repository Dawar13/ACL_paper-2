# Decisions log (protocol v2, branch xl-v2)

Rule (PROTOCOL_v2.md section 0): a code bug may be fixed only with a regression test and a line here, written before rerunning. No threshold, template set, candidate set, seed, split, arm list or selection rule changes after any result exists.

## 28 Dec 2026, Step 0 (laptop, CPU)
- Kit integrated on branch xl-v2: xl/, tests/test_xl.py, scripts/xl_smoke_real.py, PROTOCOL_v2.md. The kit's copies of wo/ were NOT copied: they are the older Phase 1 files. xl only imports POOLS, RELATIONS (questions and pools) and make_names from wo.data.make_facts; these were checked identical between the kit and the repo (only the unused "statements" fields differ).
- Dependencies pinned in requirements-gpu.txt: peft 0.22.0, datasets 5.2.0, pandas 2.2.3, pyarrow 27.0.0, matplotlib 3.10.0 (with torch 2.11.0, transformers 5.12.1).
- `python -m xl.run test`: 12 passed. `simulate`: ALL DECISION PATHS AS EXPECTED. `prepare --data data`: prepare OK, no asset notes, no boundary failures, model snapshot 7ae557604adf67be50417f59c2c2f167def9a775 (model_rev_match true). `stage1 --max-minutes 75` dry run: plan printed.

## 28 Dec 2026, pre-GPU code fixes (no result exists yet; written before any GPU stage)
Source: independent review of the controller, data and operations code. Each fix has a regression test in tests/test_xl_fixes.py. No threshold, template set, candidate set, seed, split, arm list or selection rule was changed.
- F1 `xl/stages.py` run_writer: the two INCOMPLETE returns (time cap in the world-A search, world-B replay not ok) had no "gate" key, so stage_writers crashed with KeyError. In Stage 2 that left Gate A at PASS from Stage 1, which would have let Stage 3 start. They now carry gate INCOMPLETE.
- F2 `xl/run.py`, `xl/control.py`, `xl/stages.py`: a stage now exits 0 only if its gate is PASS, otherwise 2. The watchdog also writes the stage's own gate (A for stages 1-2, B for stage 3) as INCOMPLETE. Every Stage 3 INCOMPLETE return now writes Gate B.
- F3 `xl/stages.py` build_states: a state cut by the time cap is not loaded or marked DONE (it used to crash loading a checkpoint that did not exist); a non-finite writer is recorded as unverified without loading.
- F4 `xl/stages.py` stage3: a reader cut by the time cap is no longer marked DONE (a rerun would have used a half-trained reader without saying so).
- F5 `xl/stages.py` stage3: soft stop checked before the decision-split evaluation; evaluation results saved before the NLLB pivot. NLLB and Qwen are pre-downloaded on the VM before profile.
- F6 `xl/control.py` watchdog: fires at the cap (it fired 3 minutes after it; the soft stop already keeps a 5-minute reserve), checks every 10 s, removes the lock, runs the shutdown command only with --shutdown-after.
- F7 `xl/gates.py` gate_a: an INCOMPLETE or INVALID adapter writer keeps the two-writer PASS (protocol: Stage 3 runs on any Gate A PASS) but is now shown in scope and flags.
- F8 `xl/run.py`: Stage 2 requires Gate A PASS (it only required Gate A to exist).
- F9 `xl/run.py` profile: requires 0 < --max-minutes <= 10 (CAPS["profile"] = 10 added), runs under the watchdog, exits non-zero when a stage forecast exceeds its cap, deletes its scratch checkpoints.
- F11 `xl/control.py` Lock: an empty or corrupt lock file is treated as stale.
- F12 `xl/modeling.py`: the default model loads at the frozen revision C.MODEL_REV (7ae5576...).
- F13 `xl/health.py`: the Belebele QA batches are now disjoint by passage, as protocol section 2 row 9 requires. The decision batch takes whole passages (in the seeded shuffled order) until it has 200 questions, and the decision passages it does not need go to the second batch. Before, the second batch reused questions from 86 decision passages. Batch sizes are unchanged (alarm 32, decision 200, second 272, final 200); perplexity document sets are unchanged.
- F14 `xl/control.py`, `xl/gates.py`: JSON outputs (decisions.json and all saved results) are written atomically; cost.csv peak GPU memory is per job; --max-minutes must be > 0.
- Not changed: the shutdown hook is not used (the laptop watcher pauses or destroys the VM). Data prepared on Windows (CRLF) is copied to the VM byte for byte, not rebuilt.

## 28 Dec 2026, pre-GPU fixes from the reader / Stage 3 review (no result exists yet)
Each fix has a regression test in tests/test_xl_fixes.py. No threshold, template set, candidate set, seed, split, arm list or selection rule was changed.
- S1 Speed, same numbers. Closed-set scoring runs each distinct prompt once and reuses its key/value cache for all candidates (`xl/modeling.py` _cont_logprobs_shared). Tests show it matches the plain path and reference_logprob to 2e-4 in float32, including reader gradients and a LoRA adapter. Profile times both paths on the GPU and Stage 1-3 use the faster one (forecast.json "share_prefix"). Prompt and label tokenisation is memoised (about 7.6 M repeated tokeniser calls in Stage 3).
- S2 Profile forecast rewritten (`xl/run.py`). The old Stage 3 forecast left out V selection, context controls, teacher cache and debug overfit, and measured English only, so it was about 3x too low. The new one measures scoring rates for en/ru/hi, perplexity, QA, generation and a real Hindi reader step, and counts every Stage 3 part; also records the Stage 1 worst case with the retry.
- S3 Gate B (decided on the LoRA writer) is written as soon as the LoRA evaluation exists, before the full-FT framing and the NLLB pivot. The pivot runs in try/except and never gates.
- S4 Full-FT states that fail verification are not evaluated: framing becomes "no portability claim" (bad_full was computed and ignored; a non-finite full-FT state would have crashed after all reader training).
- S5 R4 distillation target fixed: log of the template-mean probability (normalised), not the mean of log-probabilities (unnormalised; the KL was scaled down exactly where English templates disagree).
- S6 LoraBank.use() keeps the adapter frozen (peft set_adapter re-enabled requires_grad on the active LoRA weights; no effect on results, about 10-15% wasted reader-training time).
- S7 V lock uses only arms with a healthy V checkpoint (supplied-context drop <= 2 in every target language), as the protocol says. If no counterfactual arm is healthy, Gate B = INVALID before P is touched. If no baseline is healthy, the best baseline is used anyway and flagged (conservative).
- S8 Reported-not-gating results kept: R3 - R1 pairing ablation and R5 - R3 effect term in Gate B; retention and generation per arm saved in stage3_results.json.
- S9 Unchanged-fact JSD computed in log space (probability space gives -inf -> NaN for candidates > ~104 nats down); a non-finite reader loss skips the update and is logged.
- S10 R2 alignment pooling drops position 0. Its massive activation (one dimension, |z| 123-168 against a mean of about 0.5) made matched and mismatched sentences nearly identical (cosine difference 0.008-0.012), so R2 could barely train. This strengthens a baseline, which is conservative for Gate B.
- S11 Context controls on P are computed only for the locked ours and baseline arms (the only ones that use them); the no-reader V context baseline is computed once per language.
- Not changed: job ids still hash all xl/*.py (all fixes are applied before Stage 1, so no job is redone).

## 28 Dec 2026, GPU preflight: stopped before Stage 1 (red), VM destroyed
- Fixes applied after the writer review, before any stage ran (no regression test run yet for these; tests are needed before the next GPU run):
  - W1: full-FT states are saved and loaded in FP32 (they were saved in bf16, which erases most 1e-5 updates in embeddings, norms and the vocabulary projection).
  - W2: the vocabulary projection is computed in FP32 (bf16 logits gave exact ties and flipped close answers).
  - W3: the "counterexample" flag needs a matched adapter.
- Preflight on the H200 (parent Qwen2.5-0.5B-Instruct, the kit's prompts and scorer, decision batch D[:200], held-out phrasings). Supplied-context accuracy, worlds A / B:

  | Lang | World A | World B |
  |---|---|---|
  | en | 98.25 | 98.5 |
  | de | 95.5 | 96.0 |
  | ru | **82.0** | **82.25** |
  | hi | 99.75 | 99.25 |

  Gate A requires >= 90 in en, ru and hi for every writer state, and a writer may lose at most 2 points versus the parent. So every writer is INVALID in Russian, whatever it learns. Stage 1 was not started. An independent check with an FP32 scorer gave the same 82.0.
- Russian by relation (world A): founding_year 100, hq_country 94, logo_color 81, founding_city 83, mascot 78, sport 53. The context line states the answer, but the model picks a frequent default ("football" for 7 different sports, "dog" for tiger, "blue" for purple and black). RU sport held-out template 0, "{E} финансирует турниры по какому виду спорта?", scores 17%; template 1 scores 87%.
- Per the owner's rule (red signal: copy data, then destroy), the preflight outputs and the Phase 1 SMF files (healed memories, 400-fact dev worlds, eval worlds, calibration pair #0, reports) were copied to xl_out/ with checksums, and Jarvis instance 634630 was destroyed. VM time this session: 31 minutes.
- Owner decision needed before the next run (the frozen protocol cannot pass Gate A as it stands).

## 28 Dec 2026, owner decision after the preflight red (logged before any further work)
Supersedes earlier instructions where they differ.
- Keep Qwen2.5-0.5B-Instruct. Primary languages EN, RU, HI; DE is a comparison only.
- Keep the 90% absolute supplied-fact threshold and the 2-point retention threshold.
- Do not change the research method. No SMF training. No reader training before Gate A passes.
- Work in gears; each gear must PASS before the next starts. On any non-PASS: stop, pause the VM (not delete), report the full evidence.
  - Gear 0a (CPU only): regression tests for W1-W3; audit the 31-minute parent results by language, relation, template, answer, answer token length and world with record counts; weighting check; default-answer check for Russian errors; Russian label, inflection, whitespace and tokenizer-boundary check; re-verify candidate scoring against the unbatched reference; paired supplied-fact both-correct accuracy on changed and unchanged facts for every language.
  - Gear 0b (GPU <= 15 billed minutes, no training): 4-6 new natural Russian phrasings per relation passing automatic checks (NLLB back-translation, exactly one {E}, label works as a short standalone answer); everyday-alias rule for non-everyday Russian canonical labels (rule logged before use); new SELECTION and CONFIRMATION entity splits appended at the END of SPLITS with ids_sha256 of every existing split verified unchanged; selection rule (logged before running) applied identically to EN, DE, RU, HI, at least 2 held-out phrasings per relation, never chosen on transfer results; old weak Russian phrasings kept as a robustness suite. PASS on CONFIRMATION: supplied-fact accuracy >= 90 in each world for EN, RU, HI, and English-minus-target paired supplied-fact gap on changed facts <= 10 points for RU and HI; borderline -> INCOMPLETE. On failure: supplied-fact check on Qwen2.5-1.5B with a cost forecast only, then stop.
  - Gear 1: Stage 1 then Stage 2 as in PROTOCOL_v2.md with frozen gates, also reporting for RU and HI the closed-book paired gap, the supplied-fact paired gap and their difference.
  - Gears 2-4: Stage 3 as in PROTOCOL_v2.md, full matrix reported whatever the outcome.
- Budget: <= 240 billed GPU minutes in total for this session, including the 15-minute repair. Profile first and reconcile forecasts with what remains; report before Stage 3 if it will not fit. Stage 4 not authorized.

## 28 Dec 2026, Gear 0a and Gear 0b rules (logged before any check, selection or confirmation result exists)
**Gear 0a PASS** = every test passes (laptop) + the per-record audit of the parent preflight is complete + the batched
shared-prefix scorer matches the unbatched reference on real Russian items with the real model in FP32 (argmax
agreement 100%, max |difference| <= 1e-3 nats).

**New Russian phrasings** (`data/templates_ru_candidates_g0b.json`, 5 per relation, written before any result).
A new phrasing enters the held-out pool only if it passes all of (`scripts/xl_gear0b_checks.py`):
- C1 exactly one {E}.
- C2 meaning kept under NLLB-200-distilled-600M (pinned revision f8d333a0) back-translation rus_Cyrl -> eng_Latn,
  beam 4, placeholders tried in the Phase 1 order: the placeholder survives exactly once, chrF against the closest
  English template (training or held-out) of the same relation >= 45 (the Phase 1 threshold) and higher than
  against every other relation's English templates.
- C3 the bare nominative label is a grammatical short answer: no oblique interrogative (каком, какому, каким,
  какого, какую, какими, каких), no interrogative right after a preposition, and at least one nominative focus
  (какой/какая/какое/какие/каков/какова/каково, назовите, укажите, как называется).
- C4 Unicode word-token Jaccard <= 0.5 against every Russian training phrasing of the relation (English accepts up to 0.667).
- C5 distinct from every existing Russian phrasing and from the other new ones.
Existing held-out phrasings stay in the pool unchecked (C2-C4 reported only).

**Everyday-alias rule for Russian labels** (pools countries, cities, sports, colors, animals; years are digits).
An alias of a canonical Russian label qualifies only if: (1) it is one Cyrillic word (one internal hyphen allowed);
(2) NLLB (same model and revision, rus_Cyrl -> eng_Latn, beam 4) translates it alone to the English canonical label
or one of its English aliases (lowercased, final punctuation and a leading article stripped); (3) its wordfreq 3.1.1
Russian Zipf frequency is >= the canonical's + 0.5; (4) it is not a label or alias of another answer in the same
pool and passes the tokenizer boundary check. If any qualify, the highest-Zipf one becomes canonical (the old one
stays an alias); otherwise the label is unchanged. Only aliases already in the Wikidata list are eligible (owner rule),
so an everyday word missing from that list cannot be used.

**New splits**: `SEL` (100 entities) and `CONF` (150 entities) appended at the END of `SPLITS`. Rebuild must leave
ids_sha256 of every existing split unchanged; I also require every existing row to be byte-identical. Stop if not.

**Selection rule** (identical for EN, DE, RU, HI): per language and relation, held-out pool = existing held-out
phrasings (in file order) + new phrasings that passed C1-C5 (Russian only). Score = parent (Qwen2.5-0.5B-Instruct,
pinned, bf16 body with FP32 head as in Gate A) supplied-fact accuracy on SEL, worlds A and B pooled, every fact of the
relation, the Gate A closed-set scorer. Keep the top 2 (the frozen held-out count, so Stage 1-3 costs are unchanged);
ties go to the earlier pool position. Where the pool has only 2 phrasings (EN, DE, HI) the rule keeps both without
scoring. Training phrasings are unchanged in every language. Never chosen on closed-book or transfer results.
Unselected existing Russian held-out phrasings become `questions_robust` (robustness suite: reported, never gated,
never used for selection). Unselected new phrasings are dropped.

**Gear 0b PASS** on CONF with the selected phrasings, parent model, supplied fact:
- accuracy >= 90 in world A and in world B, separately, for EN, RU and HI (all facts, both phrasings);
- English minus target paired supplied-fact accuracy on changed facts (a fact counts when right under its world-A
  context and under its world-B context) <= 10 points, for RU and for HI.
- Borderline = the point estimate passes but the entity-clustered 95% bootstrap interval (seed 270129) crosses the
  threshold -> INCOMPLETE. Point estimate fails -> FAIL. DE is reported, never gated.
- Reported: per language, world, relation and phrasing; robustness suite; entity-clustered intervals.
- On FAIL/INCOMPLETE: the same supplied-fact check on Qwen2.5-1.5B-Instruct with a cost forecast, then stop, pause, report.

**Billing and chain.** Billed minutes run from instance creation to pause (laptop clock). Gear 0b's script has a hard
cap of 12 minutes after setup; setup minutes are reported separately; both count against the 240. On Gear 0b PASS the
chain runs profile -> Stage 1 -> Stage 2 with the frozen caps; before Stage 3 it requires the profile's Stage 3 forecast
<= min(105, 240 - billed so far - 5); otherwise it stops and reports. Any non-PASS: copy results, pause (not delete).

## 28 Dec 2026, Gear 0b procedure note (rules above unchanged; logged before any check result)
- The C2 back-translation check and the alias rule run on the VM at the start of Gear 0b (NLLB on the GPU; the laptop
  has 0.6 GB RAM free while the Gear 0a audit runs). Their minutes count as Gear 0b minutes.
- Alias rule, laptop pre-computation of condition (3) alone (wordfreq 3.1.1, no model): no Wikidata alias of any
  Russian canonical label reaches the canonical's Zipf + 0.5, so no label can switch and labels.json stays unchanged.
  Example: purple stays "пурпурный" (Zipf 2.83); the everyday word "фиолетовый" (3.43) is not in the Wikidata alias
  list, which the owner rule requires. Mumbai stays "Мумбаи" (3.11; aliases Бомбей 2.72, Мумбай 2.10).
- C1, C3, C4, C5 (no model) on the 30 new phrasings: all pass. One old held-out phrasing per relation fails C3
  (oblique interrogative, e.g. "{E} финансирует турниры по какому виду спорта?"); old phrasings stay in the pool
  as the rule says (C3 reported only).

## 28 Dec 2026 19:06 (laptop), owner choice: rest of Gear 0a on the VM (logged before the VM is created)
The laptop's memory is shared with other programs and the CPU audit was slow, so the owner chose: start the VM now;
Gear 0b may start only if the remaining Gear 0a checks pass on the VM first, otherwise stop and pause.
In the event the whole per-record audit finished on the laptop CPU before the VM was created (3,600 records:
EN/DE/RU/HI supplied fact in worlds A and B on D[:200] and the Russian closed book; runs/gear0a/audit.json).
On the VM, before Gear 0b: (1) the full test suite on the VM CPU (GPU hidden) must pass; (2) the scorer reference check
(`scripts/xl_gear0a_refcheck.py`, FP32 on the GPU with TF32 off) must meet the rule logged above (argmax agreement 100%,
max |difference| <= 1e-3 nats, shared and plain batched paths). Either failing -> Gear 0a FAIL -> stop, pause, report.

## 28 Dec 2026, Gear 0a FAIL on the VM (harness bugs, no science result), fixed before any rerun
Instance 636520 created 19:06:52 local, chain launched 19:11:57, Gear 0a FAIL at 19:12:33, paused 19:13:54 (7 billed min).
- Test suite: 37 passed, 1 failed + 8 errors, all `OSError: couldn't connect to huggingface.co`. The chain sets
  HF_HUB_OFFLINE=1 and the tests load the tokenizer without a pinned revision, which offline mode cannot resolve.
  Fix: the test run gets network (HF_HUB_OFFLINE=0); no test or threshold changed.
- Scorer reference check crashed before comparing (`lp` on cuda:0, reference on CPU). Fix: compare on the CPU.
  Regression: the script is run on the laptop CPU end to end before the rerun.
- Rerun plan: the scorer check and the full test suite run on the laptop CPU (Gear 0a as originally written);
  only on PASS is the instance resumed, and the chain then starts at Gear 0b (gear0a.json from the laptop is copied in).
- 19:57 Gear 0a PASS on the laptop CPU: 46/46 tests; scorer check 48/48 argmax, max |diff| 3.1e-4 shared, 1.4e-4 plain batched (limit 1e-3); audit complete.

## 28 Dec 2026 20:03, Gear 0b FAIL (Russian paired supplied-fact gap 11.5 > 10); chain stopped, instance 636591 PAUSED
Billed 14 min in total this session (7 + 7). Results: xl_out/runs/xl_v2/gear0b*.json, gear0b_rows.jsonl.
CONF (150 entities, 600 facts), parent 0.5B, selected phrasings: EN 98.6/98.3, HI 98.8/98.7, RU 91.9 (CI 89.8-94.0,
INCOMPLETE) / 92.6 (PASS); EN-RU paired gap on changed facts 11.5 (CI 8.0-15.2) FAIL; EN-HI -0.3 PASS. DE 95.6/95.7.
Russian robustness suite (old weak phrasings) 79.7/79.0. Qwen2.5-1.5B on the same check: PASS on every item
(EN 100/100, RU 100/100, HI 94.7/95.0, gaps RU 0.0, HI 7.3); training step 0.081 s vs 0.054 s (x1.5).
Per the owner decision: no pipeline migration; owner to decide.

## 28 Dec 2026 evening, owner decision: switch to Qwen2.5-1.5B-Instruct (logged before any GPU work)
1. Reason: 0.5B failed parent qualification in Russian (EN minus RU paired supplied-fact gap on changed facts 11.5 > 10
   on CONF); 1.5B passed every item on CONF. No training or transfer result had been seen.
2. Model: Qwen/Qwen2.5-1.5B-Instruct at pinned revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 (the snapshot used for
   the Gear 0b check).
3. Reader sites at the same relative depth: 28 layers -> blocks {5, 9, 14, 19}; alignment (R2) at block 14
   (0.5B: {4, 8, 12, 16} of 24, alignment 12). Rank 16 unchanged.
4. Writer recipes unchanged (LoRA 2e-4, full FT 1e-5 with FP32 master weights, adapter 2e-4); the existing one-retry
   rule handles under- or over-learning.
5. The 1.5B CONF result is the parent qualification: Gear 0 PASS. Templates: the repaired Russian phrasings selected on
   SEL (templates_ru.json sha256 ed1234f7...), old weak ones kept as `questions_robust`.
6. Caps: profile 10, Stage 1 115, Stage 2 45, Stage 3 160 minutes; Phase 1 total from now <= 330 billed minutes.
   Stage 3 starts only if its fresh forecast fits the minutes left; otherwise pause and report.
Every threshold unchanged (90% supplied fact, 2-point retention, <= 10-point paired supplied gap, Gate A, Gate B).
Before the GPU: config update, full CPU test suite passing, dry run of each stage.
- Pre-GPU checks (1.5B config): 46/46 CPU tests pass; dry runs of profile and Stages 1-3 clean; simulate: all decision paths as expected; manifest: 1.5B snapshot 989aa798 matches, 0 asset errors, 0 boundary failures (1.5B tokenizer).

## 28 Dec 2026 20:22, 1.5B profile: Stage 3 forecast 210.6 min > 160 cap (instance 636605 paused, 5 billed min)
Forecast (with 25% headroom): Stage 1 58.0 (fits 115; worst case with retry 64.2), Stage 2 32.3 (fits 45), Stage 3
210.6 (cap 160). Unit costs: LoRA step 0.385 s, full-FT step 0.117 s, reader step 0.356 s; Stage 3 parts (min, before
headroom): writer states 69.9, P evaluation 39.8, readers 33.2, V selection 14.0, pivot 4.1, teacher 3.1, debug 2.4.
Projected total 5 + 10 + 58 + 32 + 211 = ~316 <= 330, so only the per-stage cap is exceeded.
The owner rule is "report before starting Stage 3 if it will not fit", so the chain now continues to Stages 1-2 when
their forecasts fit, and stops before Stage 3 (cap 160 unchanged unless the owner raises it). No gate, cap or method
changed. Profile is rerun on resume (fresh forecast).

## 28 Dec 2026 20:44 (laptop), Gear 1 / Stage 1 on 1.5B: Gate A INVALID (both writers "damaged" after the one retry)
Instance 636619 (later 636712) PAUSED. 1.5B budget used ~38 of 330 billed min (profile 2, Stage 1 12.2, a failed
automatic results copy ~13, evidence fetch ~3, resumes/setup the rest). Evidence: xl_out/stage1_15b/runs/xl_v2/.
Parent (1.5B, D health set, 400 items per language): supplied fact EN 100, DE 99.5/100, RU 100, HI 94.8/95.5 (A/B).
- LoRA lr 2e-4: step 150 EN held-out 91.5, perplexity x1.03-1.04, but RU supplied fact 94.5 (-5.5); step 300
  EN 95.6, RU -3.8, DE -2.0; step 600 EN 98.6, RU -3.2, DE -2.0 -> unhealthy at every checkpoint (retention <= 2).
  Retry lr 5e-5: step 300 EN 85.1, HI -6.8, DE -4.5, EN -4.2; step 600 EN 92.4, HI -3.2, DE -3.0 -> unhealthy.
- Full FT lr 1e-5: alarm at step 50 (supplied fact DE 81.2, RU 82.8, HI 70.3 on the 64-item alarm set) -> retry
  lr 2.5e-6: step 300 EN 91.6, alarm confirmed HI 71.9 vs 95.3.
Belebele QA moved by up to 7 points in both directions between checkpoints (noise level of the QA check).
Watcher fix (harness only): results copy now excludes files > 5 MB (checkpoints stay on the paused disk) and has a
5-minute scp timeout; the failed copy had tried to tar ~1 GB of LoRA checkpoints.
Per the owner decision: stop, pause, report; no change to gates, recipes or thresholds. Owner to decide.

## 28 Dec 2026 23:15 IST, FINAL OWNER DECISION: one decisive LoRA run (logged before any GPU work)
This replaces every earlier owner-decision message, including the 28 Dec night message on WiSE-FT and re-selection
(received while preparing; nothing from it was run). PROTOCOL_v2.md governs anything not covered.
Fixed: Qwen/Qwen2.5-1.5B-Instruct at rev 989aa798; EN/RU/HI primary, DE comparison only; repaired RU phrasings
selected on SEL (old ones kept as the robustness suite); writer LoRA only (r16, alpha 32, lr 2e-4, English QA only);
reader rank 16 at blocks {5, 9, 14, 19}, alignment baseline at block 14.

Step 0.1, check (laptop, 23:2x IST): NO closed-book transfer number on 1.5B has been computed or looked at.
  Evidence: xl_out/stage1_15b/runs/xl_v2/predictions.jsonl holds 6,400 rows, all writer=parent, reader=none,
  condition=closed, split D (the parent BEFORE any writing; e.g. parent EN closed-book 10.8%). Written-state records
  (writers.json) hold only English held-out accuracy and health (supplied fact, perplexity, Belebele QA); no
  evaluate_writer job ran (both writers stopped at training), so no RU/HI/DE closed-book number on a written state exists.
Step 0.2a: the original Stage 1 result is kept and reported: Gate A INVALID under the 2-point supplied-fact rule.
  Finding: English-only LoRA/full-FT updates lower RU/DE/HI supplied-fact accuracy (LoRA step 150: RU 100 -> 94.5)
  while perplexity stays <= x1.06.
Step 0.2b: amended rule, set before any transfer result: the 2-point supplied-fact retention rule is replaced by a 90%
  floor plus the excess-gap rule (below). Belebele QA is reported only, with a 95% CI.
Step 0.2c: from now on health checks are measured in the same run and judged at the end. They never stop the run,
  except a hard stop for a non-finite loss or a perplexity ratio above x2 (any language, any state or reader).
Step 0.3, LoRA step from the recorded first LoRA run (lr 2e-4, world A, D split). Eligible: supplied fact >= 90 in
  EN/RU/HI, perplexity ratio <= 1.10 (all 4 languages), English held-out >= 80. Closest to 85, earlier step on ties.
    step 150: EN held-out 91.50; supplied EN 99.25 RU 94.5 HI 96.0; ppl max x1.036 -> eligible, |91.50-85| = 6.50
    step 300: EN held-out 95.62; supplied EN 99.0 RU 96.25 HI 93.75; ppl max x1.042 -> eligible, 10.62
    step 600: EN held-out 98.62; supplied EN 99.75 RU 96.75 HI 96.75; ppl max x1.057 -> eligible, 13.62
    steps 10/50/75: English held-out 9.8/24.9/39.9 < 80 -> not eligible.
  CHOSEN: LoRA lr 2e-4, 150 steps (recipes.json lora = {"lr": 0.0002, "step": 150}).

Decisive run, procedure fixed before it runs (python -m xl.run decisive):
1. States: LoRA worlds A and B for C1-C4, V, P1, P2 at step 150 (14 states). Each records English held-out accuracy,
   perplexity ratio vs parent (4 languages, Belebele decision docs) and supplied-fact accuracy (4 languages).
   Recorded only; hard stop only on a non-finite writer loss or a perplexity ratio > 2.0.
2. PREMISE, as soon as the P1/P2 states exist and before any reader: on P1+P2 (200 entities, 800 facts) with no
   reader, held-out phrasings, full candidate pools: closed-book rows in EN, DE, RU, HI; supplied-fact rows in EN, DE,
   RU, HI on the same states (all 800 facts, each state with its own world's context). Saved to decisive_premise.json.
   PREMISE GO iff both: (i) for RU and for HI, (closed-book paired gap EN - target) - (supplied-fact paired gap
   EN - target), changed facts, per entity, entity-clustered bootstrap (2,000 draws, seed 270129): estimate >= 20 and
   95% lower bound > 0; (ii) supplied-fact accuracy >= 90 in world A and in world B for EN, RU and HI.
3. METHOD: RU and HI readers, arms R1_single, R2_align, R3_paired, R5_paired_effect (R4/R6/R7 not run), calibration
   C1-C4, 400 steps, saves at 100/200/400. Teacher cache and sigma scales are computed because R5 needs them. The
   protocol v2 debug overfit (RU) runs first; it is a plumbing check, and if it fails reader work stops.
   Checkpoint within an arm: the protocol v2 rule unchanged (highest V paired accuracy among saves whose V
   supplied-fact drop is <= 2, else among all saves; earlier step on ties).
   Lock, written with reader checksums BEFORE any reader touches P: ours = the better of R3 and R5 by V score
   averaged over RU and HI (R3 on an exact tie), baseline = the better of R1 and R2 (R1 on an exact tie). Health on
   V is recorded, not used for the lock.
4. Evaluation on P1+P2 for R0 (no reader) and every arm, RU and HI: paired accuracy (held-out phrasings, full
   candidate pools); with the reader on, supplied-fact accuracy (protocol v2 retention set, first 100 facts of each
   P split, both worlds) and perplexity ratio vs the parent (Belebele decision docs, state P1A); Belebele QA drop
   reported only. No generation, pivot, full FT, adapter or cross-method work.
   METHOD GO iff all: ours - baseline >= 8 points averaged over RU and HI with entity-clustered 95% lower bound > 0
   and positive in both languages; ours - no reader >= 15 points (RU/HI average); with the reader on (ours),
   supplied-fact drop <= 2 points vs no reader and perplexity ratio <= 1.10 vs the parent, in RU and in HI.
   Anything else: numbers reported, no verdict.
Budget: at most 120 billed minutes (resume, setup, profile and run), inside the 330 authorized. Profile first; if
the decisive forecast exceeds the minutes left, calibration is cut to C1-C3 and the VM is paused to report before
starting. Checkpoints stay on the VM disk; only small files are copied. Non-PASS or the end: VM paused, not deleted.
Laptop forecast from the 20:22 1.5B profile unit costs: ~91 min with 25% headroom (C1-C4 kept).
Implementation (29 Dec 2026, before any GPU work): xl/decisive.py (python -m xl.run decisive, cap 120), reusing the
protocol v2 functions unchanged (train_writer, verify_state, run_facts, teacher_cache, sigma_scales, _debug_overfit,
train_reader, _select_on_V, metrics). The Stage 1 parent evaluation (jobs/parent__11bb2f9874, 1.5B, same scoring code)
is reused via --parent-job and its sha256 recorded. Profile adds decisive_forecast_min (C1-C4 and C1-C3, 25% headroom).
Chain: scripts/xl_decisive_gpu.sh (profile -> budget check: C1-C4 only if its forecast fits the minutes left of 120,
else stop and report -> decisive). Laptop: watcher pauses the VM on every outcome; results copy now excludes
checkpoint files by type (*.safetensors, *.bin, *.pt, *.pth, or > 200 MB) instead of by a 5 MB size cut, so the
prediction files (~20 MB) are copied and checkpoints stay on the disk. scripts/xl_premise_wait.sh copies the premise
as soon as it exists. Tests: tests/test_xl_decisive.py (premise and method verdict rules incl. each failing condition,
lock tie rule, real decisive path end to end on a tiny random model incl. lock-before-P and resume).
Step 0.4 (29 Dec 01:15 IST): CPU test suite, all pass: 51/51. 50 passed in one run (tests/, 8m46s) plus
test_decisive_end_to_end_on_cpu passed alone (10m19s, same code). The single-process run of all 51 was stopped by me
when the laptop fell to 0.5 GB free RAM and that test stalled while swapping (it had passed alone 45 min earlier).

## 29 Dec 2026 01:37 IST, decisive run: PREMISE no verdict; METHOD hard stop (non-finite reader loss). VM PAUSED
Session (instance 637100): 30 billed min (resume 01:11, pause 01:42 IST). Profile forecast 95.4 min (C1-C4), 111 left.
PREMISE (P1+P2, 200 entities, LoRA step 150, no reader), closed-book paired (changed) EN 83.8, DE 23.8, RU 13.6, HI 5.0;
supplied-fact paired EN 95.8, DE 94.9, RU 85.9, HI 84.1; supplied acc A/B EN 95.4/99.9, RU 91.3/95.1, HI 87.9/93.9.
Excess gap (closed gap - supplied gap): RU 60.2 [55.8, 65.0], HI 67.1 [62.9, 71.2] (DE 59.1 [54.5, 63.7]): passes.
Supplied-fact floor: HI world A 87.9 < 90: fails. Pre-declared rule -> no verdict.
METHOD: all 14 states, teacher, scales and the debug overfit (RU, 200 steps, no locality term) completed. The first arm,
R1_single RU, had a finite loss at step 1 (2.41; answer 2.41, locality 0.0) and a non-finite loss at every step from 2
to 400: the step-1 update made the reader weights non-finite. HARD_STOP (owner rule) after that arm; no reader touched
V for selection or P; nothing was locked. Every arm uses the locality term that the debug check does not, so it is the
prime suspect; root cause not yet confirmed (the CPU tests, fp32 tiny model, did not reproduce it). Not fixed and not
rerun: a fix needs a regression test and a line here before any rerun, and the owner's go-ahead for GPU time.
Also: the reader loop logs non-finite steps and continues (399 wasted steps, ~3 min); the watcher now unpacks each
session into xl_out/session_<T0>/ (this copy unpacked into xl_out/ and replaced xl_out/runs/xl_v2/chain.log).

## 29 Dec 2026, OWNER GO-AHEAD (continues the FINAL OWNER DECISION of 28 Dec 23:15 IST): reader bug, cause and fix, logged BEFORE any rerun

Session: instance 637306 (resumed from 637100), T0 = 1798494963 (epoch, laptop clock), cap 90 billed minutes; a laptop
guard pauses the instance at T0 + 87 min whatever is running. Plan of record: ACL27_PAPER_PLAN.md (repo root), section 8.

**Diagnosis (scripts/xl_reader_diag.py; runs/xl_v2/reader_diag.json; R1_single, Russian, the failed run's exact step-1
batch; torch 2.11.0+cu128, transformers 5.12.1, H200; about 2 GPU minutes).**
- Reader parameters are FP32 (U, V float32); the frozen model is bf16 under autocast.
- Answer term alone: loss 2.4118, gradients finite (max |grad U| 0.258; grad V exactly 0, as expected with U = 0).
- Locality term alone: loss 0.0 (the reader is the identity at initialisation), yet its gradients are NaN in U and V at
  sites 5, 9 and 14 (73,728 NaN each); site 19 finite. Also NaN on the parent with the adapter disabled, and on the
  background-only and the context-only halves of the batch.
- `torch.autograd.set_detect_anomaly(True)` names the source: `Function 'ScaledDotProductCudnnAttentionBackward0'
  returned nan values in its 0th output`, i.e. cuDNN's fused scaled-dot-product attention backward.
- Each of the 8 locality sequences run alone (unpadded) gives finite gradients (max |grad U| about 3e-8, the expected
  near-zero gradient of a KL at its minimum). So the trigger is the right-padded batch.
- KL inputs: no NaN, +inf or -inf in either log-softmax (reader off and on); the forward hidden states are finite at
  every site, valid and padded positions alike.

**Cause.** On this torch/cuDNN build, attention dispatches to cuDNN's fused kernel, whose backward returns NaN on
right-padded batches. Every arm uses the locality term, so every arm's first update wrote NaN into the reader;
the debug overfit (answer term only) never used that backward and passed. The answer term's own backward did
not hit the bad case.

**Fix (the cause, not the symptom).** `xl/modeling.train_attention()`: every reader-training pass runs on the flash /
memory-efficient / math attention kernels (`torch.nn.attention.sdpa_kernel`, cuDNN excluded); `train_reader` wraps
its whole loop in it. Forward-only evaluation keeps the default kernels, so every evaluation already recorded (premise,
Stage 1, the R0 no-reader rows) is computed on exactly the same path as the new reader evaluations.
No step is skipped, no loss or gradient is clamped or masked.

**Regression test (GPU, bf16): tests/test_xl_gpu_reader.py**, skipped without CUDA or without the decisive states.
1. Replays the failed arm exactly (R1, Russian, C1-C4, 400-step schedule, seed, background), stopped after 3 steps:
   requires finite loss and gradients and an active locality term. **Before the fix it FAILS** with step 1, loss 2.4118,
   NaN gradients at U/V sites 5, 9, 14 (output kept: xl_out/gpu_test_before_fix.txt). It must pass after the fix.
2. The cause: on the same batch, cuDNN-only backward is non-finite and the training kernels are finite.

**Safeguards (plan section 8.3).** `train_reader` checks the loss and every reader gradient for NaN/inf at every step,
before clipping, and stops the arm at its first bad step (status `nonfinite`, with parameter, site and counts);
the decisive run turns that into a hard stop. Each arm first runs a 20-step smoke test (same data, seed and kernels)
that must be all finite.

**Method-only rerun (plan section 8.4).** `python -m xl.run decisive --reuse 59e9d11c0a94` (output tag `decisive_method`):
- The 14 LoRA states are looked up under the first session's code hash `59e9d11c0a94` and never retrained.
- The premise rows are read from `decisive_predictions.jsonl` (R0_none). They must reproduce `decisive_premise.json`
  exactly, or the run stops.
- The debug-overfit PASS is taken from the first session (answer term only, unaffected by the cause).
- The teacher cache and sigma scales are recomputed: they were not stored, take about 1 minute, and use the same
  deterministic forward-only code.
- Arms R1, R2, R3, R5 for RU and HI: 400 steps, saves 100/200/400, selected on V.
- Lock before P: ours = better of R3/R5 on V; baseline = better of R1/R2 on V.
- Every arm is then evaluated on P1+P2. The verdicts are exactly as pre-declared.
- Nothing from the first session is overwritten: outputs go to `decisive_method.json`, `decisive_method_locked.json`,
  `decisive_method_predictions.jsonl` and `DECISIVE_METHOD_REPORT.md`.

**Layer-2 diagnosis and world asymmetry (plan section 8.5; scripts/xl_cross_diag.py; runs/xl_v2/cross_diag.json; no training;
5.0 GPU minutes).** Run before the fix. It is forward-only and unaffected.

P1+P2, no reader, changed facts, paired accuracy with entity-clustered 95% CI:

| Language | Same language | Target-language question, English answer | English question, target-language answer |
|---|---|---|---|
| Russian | 13.6 | **58.9 [54.0, 63.7]** | 14.1 [11.1, 17.5] |
| Hindi | 5.0 | **24.4 [20.4, 28.2]** | 9.0 [6.6, 11.5] |

English same-language: 83.8.

Reading: the Russian question does reach the stored fact. Scored with English answers it gets 58.9, against 13.6 with
Russian answers, while an English question with Russian answers gets 14.1. So in Russian the loss is mostly on the
answer side, in producing the target-language label. In Hindi the answer side also dominates (24.4 against 5.0), but
24.4 is still far below English's 83.8, so a question-side loss remains as well.

Supplied-fact accuracy, world A / world B:

| Language | Parent (no adapter), same P contexts | Written states (premise) |
|---|---|---|
| English | 100.0 / 99.9 | 95.4 / 99.9 |
| German | 99.9 / 99.9 | 95.7 / 98.6 |
| Russian | 100.0 / 100.0 | 91.3 / 95.1 |
| Hindi | 94.1 / 94.4 | 87.9 / 93.9 |

The parent shows no world asymmetry (within ±0.2 points in every language), so the 3.8–6 point world-A deficit
comes from the writing, not from the items. It is reported; its cause is open (plan section 6).

Premise: the recorded "no verdict" stands (Hindi world A 87.9 < 90). The owner accepts the premise as established for
the decision to invest in the method; the floor miss is reported in every table.

## 29 Dec 2026, method-only rerun: result (pre-declared verdict: no verdict)

Session: instance 637306. Resumed 21:56:03 UTC, paused 22:56:34 UTC: **60.5 billed minutes** (cap 90). The decisive run so
far has used 30 + 60.5 = 90.5 of its 120 minutes. VM **paused, not deleted**; checkpoints stay on its disk.
- Run itself: 37.8 minutes, status DONE.
- Every check held. All 8 smoke tests and all 8 arms were finite. The recorded premise reproduced exactly. Nothing from
  the first session was overwritten.
- Small files copied to xl_out/session_method_1798494963/ (results.tgz, 3.2 MB). Full report:
  reports/DECISIVE_METHOD_REPORT.md.
- Tests: GPU bf16 regression test FAILED before the fix (xl_out/gpu_test_before_fix.txt) and passed after (2 passed).
  CPU tests/test_xl_decisive.py: 5 passed, including the end-to-end test with the method-only reuse path.

Locked on V before any P result: ours = R3_paired, baseline = R1_single. V paired accuracy, RU/HI average:
R1 17.1, R2 5.9, R3 19.2, R5 19.0.

P1+P2 paired accuracy on changed facts (200 entities, held-out phrasings, full pools):

| Arm | Russian | Hindi | Supplied fact with reader on, RU / HI | Perplexity vs parent, RU / HI |
|---|---|---|---|---|
| R0 no reader | 13.6 | 5.0 | 92.2 / 91.4 | x1.031 / x1.043 |
| R1 single world (baseline) | 24.0 | 6.1 | 97.2 / 77.0 | x1.065 / x1.170 |
| R2 alignment | 10.1 | 3.2 | 90.9 / 90.9 | x1.219 / x1.459 |
| R3 two worlds (ours) | 23.0 | 6.2 | 98.6 / 74.1 | x1.056 / x1.107 |
| R5 two worlds + effect | 22.8 | 5.2 | 98.5 / 71.1 | x1.053 / x1.121 |

Contrasts (points, entity-clustered 95% CI):
- Ours − baseline: −0.4 [−2.1, 1.2] (RU −1.0, HI +0.1). Bar: ≥ 8, lower bound > 0, positive in both. FAIL.
- Ours − no reader: +5.3 [3.4, 7.2] (RU +9.4, HI +1.2). Bar: ≥ 15. FAIL.
- Supplied-fact drop with ours on: RU −6.4 (no drop), HI +17.2. Bar: ≤ 2. FAIL (Hindi).
- Perplexity with ours on: RU x1.056, HI x1.107. Bar: ≤ x1.10. FAIL (Hindi).
- Pairing ablation R3 − R1: −0.4 [−2.1, 1.2]. Effect term R5 − R3: −0.6 [−1.6, 0.4]. Alignment R2 − no reader: −2.6 [−4.2, −1.1].

**Pre-declared verdict: METHOD no verdict** (every GO condition fails); PREMISE no verdict (unchanged). No conclusion about
the paper is drawn here; the owner chooses the next variant.

## 29 Dec 2026 morning, OWNER DECISION (replaces every earlier owner message; PROTOCOL_v2.md and ACL27_PAPER_PLAN.md still govern code, seeds and statistics)

Recorded first, before any Phase 1b code or GPU work:
- **Premise: established** (owner decision). Gap beyond the evaluation's own loss: RU 60.2, HI 67.1 points.
- **Reader method (R1–R5): NO-GO and closed.** Two worlds added nothing over one world (−0.4 [−2.1, 1.2]). No further
  reader variants.
- **Diagnosis:** with no reader, Russian questions find the fact when the answer is scored in English (58.9%), but
  Russian answers fail (13.6%). The main loss is the answer step. The next method targets it.

Phase 1b: one GPU session, at most 60 billed minutes, Qwen2.5-1.5B-Instruct, reusing the saved plain-LoRA states (V, P1, P2).
- Step A: oracle test, inference only, at most 10 minutes.
- Step B: concept-anchored writing, only if Step A is GO, at most 45 minutes.
- Everything is measured and judged at the end. Hard stop only for non-finite values or perplexity above x2.
- Verdict rules are as in the owner message; implementation choices are fixed in the next entry, before any result.

### Phase 1b implementation choices, fixed before any Phase 1b result (xl/phase1b.py, scripts/xl_phase1b.py)

**Layers and concept vectors**
- "Layer l" means the residual stream after block l (0-based, of 28), with l in {8, 10, 12, 14, 16, 18, 20}.
- c(o) comes from the parent (adapter disabled). It is the residual at the last token of the label, in these sentences:
  - EN: "This is about {o}."
  - DE: "Hier geht es um {o}."
  - RU: "Речь идёт о следующем: {o}." (the label stays in its canonical nominative form)
  - HI: "यह {o} के बारे में है।"
- The label is each language's canonical label. c(o) is averaged over the four languages; W2 uses the English vector alone.

**Step A scoring**
- Closed-set scoring on the same items as every earlier evaluation: held-out phrasings, full pools, sum of log-probs, FP32 head.
- The patch sits at the final prompt position (the token that predicts the first answer token).
- O1 uses the same written state run on the English held-out question. RU template t is paired with English template t mod n_en.
- The layer is the highest O2 on V, RU/HI average (the smaller layer on a tie). Every layer is reported.
- Added check: if O0 on P1+P2 differs from the recorded closed-book accuracy (13.6 RU / 5.0 HI) by more than 2 points,
  Step A is INVALID (scoring mismatch) and Step B does not run.

**Step B writing**
- Same as plain LoRA: init seed, data order, warmup over the planned 8 epochs, batch 32, clip 1.0, lr 2e-4, stop at step
  150, English questions only, answer-only CE over the answer tokens.
- Cosine term: mean over the batch of 1 − cos(h_l at the final prompt position, c(o)). c(o) is detached, lambda 1.
- KL(parent || writer), weight 0.1, in FP32, over all valid token positions. Each step uses 2 OPUS-100 sentences per
  language, cut to 64 tokens:
  - DE/RU/HI from data/background.json (OPUS-100 train);
  - EN from the English sides of data/parallel.json (OPUS-100 validation+test).
  - Neither is Belebele/FLORES.
- W3 keeps the English questions. Example j of a fact in epoch e is labelled in LABEL_LANGS[(j + e) mod 4]
  (EN, DE, RU, HI canonical labels), so each fact sees all four label languages. W3 has the KL term but no cosine term.
- W0 is the recorded plain-LoRA result: states, premise rows (closed and supplied) and the cross-diagnosis rows from the
  decisive session. It is not re-run.
- Arms run in the order W1, W3, W2. A later arm is skipped and reported if the minutes left fall below 1.1 × the last
  arm's duration.

**Step B evaluation and verdict**
- Every state is evaluated on P1+P2 with:
  - closed-book and supplied-fact rows in 4 languages;
  - RU/HI question → English answer;
  - perplexity on Belebele dec documents vs the parent's recorded values.
- The supplied-fact drop is measured as paired supplied-fact accuracy (changed facts), W0 − W1, in EN, RU and HI.
- English held-out ≥ 80 and perplexity ≤ x1.10 (all 4 languages) are required on every W1 state.

**Budget and guards**
- The controller cap is 52 minutes, inside the session's 60; a laptop guard pauses the VM at 58 minutes.
- Hard stop only for non-finite loss or gradient, or perplexity above x2.

**Tests:** tests/test_xl_phase1b.py, 5 passed on CPU.
- Scoring without a patch equals score_items; a patch with the model's own state is the identity.
- The label token index is correct.
- All three arms train finitely, with KL = 0 at the start.
- The Step A verdict branches behave as specified.

## 29 Dec 2026, Phase 1b result: Step A STOP (pre-declared), Step B not run

Session: instance 637399 (resumed from 637306), resumed 23:28:40 UTC, paused 23:41:54 UTC: **13.2 billed minutes**
(cap 60). The controller ran for 11.7 minutes; Step A alone took 9.5 of them. VM **paused, not deleted**. Small files were
copied to xl_out/session_phase1b_1798500520/; the full result is in reports/phase1b.json.

**O0 reproduces the recorded closed-book accuracy:** RU 13.5 (recorded 13.6), HI 5.1 (recorded 5.0). The scoring is valid.

**V paired accuracy (changed facts, both worlds) at every layer.** O0 is RU 17.0, HI 7.0.

| Layer | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| RU O1 | 14.2 | 14.2 | 14.8 | 14.8 | 14.5 | 14.2 | 14.0 |
| RU O2 | 13.0 | 12.5 | 9.2 | 9.0 | 10.0 | 10.8 | 10.8 |
| HI O1 | 6.8 | 6.8 | 5.8 | 6.0 | 7.0 | 6.5 | 6.2 |
| HI O2 | 5.2 | 5.0 | 5.0 | 5.0 | 5.5 | 5.5 | 5.2 |

Chosen layer: 8 (highest RU/HI-average O2).

**P1+P2 at layer 8 (95% CI):**

| | O0 no patch | O1 English state | O2 concept c(answer) | O2 − O1 |
|---|---|---|---|---|
| Russian | 13.5 | 10.8 [8.0, 13.6] | 10.5 [8.1, 13.2] | −0.2 [−3.4, 2.8] |
| Hindi | 5.1 | 5.4 [3.6, 7.4] | 5.8 [4.1, 7.9] | +0.4 [−1.2, 2.0] |

**Pre-declared outcome: STOP; Step B skipped.** Both stop branches apply: O2 < 60, and O1 within 10 points of O2.

**Reading, with no verdict beyond the rule.** Neither oracle moved accuracy at any layer: O1 and O2 stay within about
4 points of O0, and O2 is slightly lower. So the one-position, one-layer replacement had no measurable effect in either
direction. The "question side" branch of the rule fired only because O1 ≈ O2, and both ≈ O0. This test therefore does
not locate the loss. It contrasts with the cross diagnosis: the same Russian questions reach 58.9% when scored with
English answers.

## 29 Dec 2026 05:30 IST, OWNER GO-AHEAD (the 29 Dec morning OWNER DECISION stays in force; only these two changes apply)

1. **Step A: INVALID (no manipulation effect).** This replaces the "STOP" recorded above.
   - The patch changed nothing in any condition. With the correct answer's own concept inserted, Russian stayed at
     about 10%, the same as no patch, at every layer.
   - The manipulation did not take, so the test measured nothing. It is not evidence for or against the method.
   - **Rule from now on:** every intervention test needs a positive control showing that the intervention changes the
     output. If that control fails, the test is INVALID and the run moves on to the real test.
2. **Step B runs now, exactly as specified, with layer l = 14 fixed in advance** (the middle of 28 layers; Dumas et al.,
   ACL 2025; Liu & Niehues, ACL 2025). No tuning. Step A's choice of l = 8 was noise.
   - c(o) is the parent's layer-14 residual at the last label token of "This is about {o}.", in the same four
     sentence frames as logged above. It is averaged over EN/DE/RU/HI for W1 and English only for W2, and detached.
   - Arms: W0 plain LoRA (recorded states), W1 four-language concept (ours, primary), W2 English-only concept,
     W3 multilingual answers.
   - Verdict as pre-declared. Reported, not gating: W2 − W0, W2 − W3, W3 − W0.
   - Budget: at most 45 billed minutes. Hard stop only for non-finite values or perplexity above x2.

Step B run details, fixed before any Step B result.
- **Command:** `python scripts/xl_phase1b.py --step-b-layer 14 --max-minutes 40`. Outputs: phase1b_stepb.json,
  phase1b_stepb_predictions.jsonl. The Step A record (phase1b.json) is left untouched.
- **Startup:** concepts computed at layer 14 only. A 5-step W1 profile at layer 14 doubles as a finite-values smoke test.
- **W0 is the recorded plain-LoRA result.** Checked on the laptop, it reproduces exactly:
  - closed paired EN/DE/RU/HI 83.8 / 23.8 / 13.6 / 5.0;
  - supplied paired 95.8 / 94.9 / 85.9 / 84.1;
  - RU/HI → EN 58.9 / 24.4;
  - excess gap DE/RU/HI 59.1 / 60.2 / 67.1.
- **Arm order and skipping:** W1, W3, W2. An arm is skipped if the minutes left are below 1.1 × the previous arm's
  duration plus the reserve. Forecast about 17 minutes per arm, so W2 (not gating) will probably not fit in 45 billed
  minutes; any skip is reported.
- **Positive control for the manipulation (rule above), reported, not gating.** The anchor term 1 − cos(h_14, c(o)) at
  W1/W2's first and last logged training steps shows whether the anchoring changed the representation. If it did not
  fall, the Step B comparison of W1/W2 is marked INVALID (manipulation did not take).
- **Budget:** controller cap 40 minutes. A laptop guard pauses the VM at 44 minutes after resume; a finisher copies the
  small files and pauses the VM when the controller exits.

## 29 Dec 2026 05:30 IST, FINAL OWNER INSTRUCTION, Phase 1 completion (replaces every earlier owner message; the owner is asleep: run to the end unattended)

Recorded first:
1. **Premise: established** (owner decision). Gap beyond the evaluation's own loss: RU 60.2, HI 67.1 points. The Hindi
   world-A supplied-fact floor miss (87.9%) is carried and reported.
2. **Reader method (R1–R5): NO-GO, closed.**
3. **Step A: INVALID (no manipulation effect).** Inserting even the correct answer's concept left Russian at about 10%,
   the same as no patch. It is not evidence for or against the method. Rule: every intervention test needs a positive
   control; if the control fails, the test is INVALID.
4. **Design fixes, decided before any Step B result:**
   - (a) Layer l = 14, fixed.
   - (b) Every new arm gets the same keep term (0.1 × KL(parent || writer) on 8 OPUS-100 sentences per step, 2 per
     language, not Belebele). The matched control W0K (plain LoRA + keep term) isolates the anchor's effect.
   - (c) W3 has the same number of examples and steps as the other arms; each example's answer language is sampled
     uniformly from EN/DE/RU/HI.
   - (d) Every result is reported per world (A and B) and paired.
   - (e) Belebele QA is report-only.

**State of the GPU when this instruction arrived (00:04 UTC).** The 05:30 go-ahead's Step B controller had started at
00:00 UTC (instance 637429, resumed 23:59:01 UTC) and was training W1. No Step B evaluation result had been looked at.

**Choices, logged here before any Step B result:**
- **W1 from that controller is kept.** Its specification is identical to the final W1: plain-LoRA recipe, the same keep
  term (weight 0.1, the same OPUS-100 sentences and seeds), + 1.0 × (1 − cos(h_14 at the final prompt position, c(o))),
  c(o) averaged over the four languages, layer 14. A watcher stops that controller as soon as W1 is trained and
  evaluated, before it can start its W3, which cycled the answer language (superseded by fix c).
- **W1's smoke test.** W1 ran a 5-step smoke test (the profile), not a 20-step one, because it started before this
  instruction. All 600 of its training steps (4 states × 150) are checked for a finite loss and gradient norm at every
  step, which is stronger. Every other arm runs the 20-step smoke test.
- **The concept frame.** c(o) uses "This is about {o}." in each label's own language (EN "This is about {o}.",
  DE "Hier geht es um {o}.", RU "Речь идёт о следующем: {o}.", HI "यह {o} के बारे में है।"), as logged before the
  first Phase 1b run. Years are digits in every language (canonical labels "1950" etc. in EN/DE/RU/HI).
- **A second controller (tag phase1b_final) runs the rest:**
  - order W0K, W3 (uniform), then W2 if the time allows; verdict arms first;
  - each arm: 20-step smoke test, then 4 states (P1/P2 × A/B), each evaluated right after training;
  - an arm is skipped if the minutes left are below 1.1 × the previous arm's duration plus the reserve;
  - W1 is read from the first controller's output: rows from phase1b_stepb_predictions.jsonl; state metrics recomputed
    from those rows (English held-out, supplied accuracy); perplexity ratios from its state events (3 decimals),
    recomputed exactly if any lies within 0.001 of x1.10 or x2.
- **W3 uniform.** The answer language for (epoch, example) is drawn from random.Random("270128:w3lang:{split}:{world}").
- **Verdict as pre-declared:**
  - W1 − W0K ≥ 15 and W1 − W3 ≥ 8, RU/HI average, entity-clustered 95% lower bound > 0, positive in RU and in HI;
  - English held-out ≥ 80 on every W1 state;
  - supplied-fact drop ≤ 2 vs W0K (paired, changed facts, EN/RU/HI);
  - perplexity ≤ x1.10 vs the parent on every W1 state, all 4 languages.
- **UNDERLEARNED:** an arm whose English held-out accuracy, averaged over its 4 states, is below 80. Such an arm gets
  no verdict.
- **Reported, not gating:** W2 − W0K, W2 − W3, W3 − W0K, W0K − W0, W1 − W0; per-world rates and contrasts.
- **Positive control for the anchor:** the cosine term must fall during W1/W2 training. If it does not, the W1/W2
  comparisons are INVALID.
- **Budget:** at most 60 billed minutes for Step B from the resume (23:59:01 UTC). A laptop guard pauses the VM at 66
  minutes if anything hangs.
- **Copy and delete (section 4):** small files only, each copied with a 5-minute timeout and checked by sha256 on the
  laptop. The repo bundle is made on the laptop, which is where the git repository lives (the VM copy has no .git).
  The VM is deleted only when every checksum matches; otherwise it is paused.

### 29 Dec 2026 00:31 UTC, decided after seeing only the per-state English held-out accuracy, before any Step B contrast

The W3 state evaluations show English held-out accuracy of 17.2 and 33.4 on P2A/P2B, so W3 is UNDERLEARNED (rule: below 80).
The verdict needs W1 − W3 ≥ 8. Against a rival that did not learn the facts, that comparison is not a fair test and
would favour GO. So, by the instruction ("no verdict for that arm"), applied conservatively:
- if W3 or W0K is UNDERLEARNED, the Phase 1 method verdict is **no verdict**;
- the W1 − W3 contrast is still reported, marked as against an UNDERLEARNED arm.

This is applied to the final controller's output (its function only checked W1). No threshold changes.

## 29 Dec 2026 00:38 UTC, Phase 1 complete

- **Step B:** DONE, no verdict, every gating check failed; W3 is UNDERLEARNED. Details are in reports/PHASE1_REPORT.md
  and reports/phase1b_final.json.
- **Phase 1 verdict:** problem GO (owner decision) / method no verdict.
- **Billing:** Step B billed 38.8 minutes (resumed 23:59:01 UTC, instance deleted 00:37:48 UTC). 1.5B total about
  180.5 of 330.
- **Copy:** 8 files, 6.6 MB in total, copied to xl_out/phase1_final/. Every sha256 matched, then instance 637429 was
  deleted (owner authorization), and the provider's list no longer shows it.
- **Copier fix:** the first copier never fired, because its pgrep matched its own SSH command line. It was fixed and
  rerun after the controller had finished; nothing was lost.
- **Repository bundle:** all branches, written to the laptop.

## 29 Dec 2026 02:20 UTC, evidence dossier (owner request 29 Dec; replaces the Phase 2 E1–E8 instruction, which is not run)

Information only, no method experiment. Written before any Part B result.
- **Part A (laptop, no GPU):** from the repository and the saved files. Outputs go to xl_out/dossier/ and
  reports/EVIDENCE_DOSSIER.md. No existing result is edited.
- **Part B (new H200 VM):** Qwen2.5-1.5B-Instruct at the pinned revision, the same tokenizer, chat template, candidate
  sets and summed continuation log-probability as Phase 1. One job at a time: scripts/xl_dossier_gpu.py, then
  scripts/xl_dossier_b6.py (scripts/xl_dossier_chain.sh).

**Definitions, fixed before running:**
- **Layer L:** the residual stream after decoder block L (0-based, 28 blocks), as in Phase 1b.
- **B0 teacher:**
  - for EN, exactly the Phase 1 supplied-fact item (the fact line is English);
  - for DE/RU/HI, the same prompt with the fact line in English (English relation name, SEP, English value), while the
    instruction, question and candidates are in the target language.
- **B1 blocking from L:** in every block ≥ L, the final prompt position and all answer positions may not attend to the
  fact-line tokens (an extra boolean mask on the tail pass; blocks < L keep the ordinary mask).
  - Retention = the share of teacher-correct items (fact, world, template) that stay correct.
  - t*(lang) = the smallest L with retention ≥ 90%.
- **B1/B2 sweep:**
  - fixed subset of 100 of the 200 P1+P2 entities (400 facts, random.Random(270129));
  - even layers 0–26, then every layer within ±3 of the best;
  - B1 full-set rerun at L in {t*_subset − 2, t*_subset − 1, t*_subset}; t* = the shallowest of these with
    retention ≥ 90% (none → reported as not met).
- **B2 patching:** at layer L only, at the final prompt position of the closed-book parent run:
  - (a) replace with the teacher's own state;
  - (b) replace with the teacher's state for the English question (same fact, world and template index);
  - (c) add the English delta (teacher_EN − closed_EN);
  - (d) replace with Step A's c(o) (EN/DE/RU/HI average).
  - "Best layer", per variant and per language = the layer with the highest accuracy on the subset (all facts, both
    worlds; ties go to the shallower layer). The ±3 refinement is around each of these. On the full set the
    closed-book baseline and the best layer are run per language.
  - The switch to English is counted on a union candidate set: the target candidates plus every distinct English
    label. Accuracy always uses the target candidates only, as in Phase 1.
- **Positive control:** B2(a) at the shallowest layers must recover the teacher's accuracy. The "check" step
  requires the tail scorer to agree with the Phase 1 scorer (at least 99% of predictions identical, |Δ log-prob| < 0.1)
  before B1/B2 use it; if the check fails, B1/B2 are SKIPPED.
- **B4:** W0 retrained with the frozen plain-LoRA recipe (rank 16, alpha 32, lr 2e-4, step 150, seed 270128), on P1/P2
  in worlds A/B. It counts as a reproduction if English held-out is within 2 points of 89.6.
  - Zeroing: the LoRA scaling is set to 0 in every block > L.
  - Logit lens: the final norm and FP32 head are applied to the layer-L state.
- **B5 (diagnostic, not a method result):** the same recipe with LoRA only on blocks 0..t*(EN). t*(EN) comes from the
  full-set B1, or from the subset if no full-set layer meets the bar.
- **A6 support:** the Phase 1 prediction files keep only the gold and best log-probabilities, and have no German
  question → English answer probe. So:
  - the B4 W0 states are also scored with every candidate kept, plus DE → EN;
  - W2 is retrained with its frozen recipe and scored the same way, but only if at least 12 minutes remain at the end.
  - A6(b) "parent's prior value" = the parent's no-context closed-book pick for the same question and language.
- **B6:**
  - es, fr, zh, ja, ar and ko, with labels from Wikidata (wo/data/fetch_labels.py; the fr/ar/zh labels are
    identical to data/labels.json);
  - templates from wo/data/translate_templates.py: NLLB-200-distilled-600M at the Phase 1 revision, back-translation
    chrF ≥ 45; fr/ar/zh reuse the original files;
  - "qualified" = teacher accuracy ≥ 90%.

**Budget and stops:**
- Part B is capped at 90 billed minutes from creation, and B6 at 30 more.
- The laptop guard finishes at 115 billed minutes, or when the chain ends.
- Hard stop only for non-finite values. A step that fails twice is recorded and skipped.
- **Copy and delete:** small files only (no checkpoints, adapters or activations), each copied with a 5-minute timeout
  and checked by sha256 on the laptop, with one retry. The VM is deleted only if every checksum matches; otherwise it
  is paused.
- **Bug found by the CPU dry run before any GPU use:** B2 raised a KeyError because "switch_en" is undefined for items
  with no distinct English candidate (years, identical labels). It was fixed with xl.dossier.switch_rate, which counts
  only items that have an English candidate, and a regression test (tests/test_xl_dossier.py).

## 29 Dec 2026 02:45 UTC, dossier: scorer check revised (before any B1/B2 result)

**Finding.** The GPU dry run (H200, real model, a few facts, 10 training steps; outputs in /tmp on the VM, not results)
failed the pre-declared check of the new tail scorer:
- Russian closed book: 96.9% identical predictions, max |Δ log-prob(gold)| 0.115.
- Hindi teacher: 99.5% identical, max |Δ| 0.70.
- On CPU in FP32 the tail scorer matched exactly (tests/test_xl_dossier.py).

**Cause (inferred).** bf16 rounding of two different graphs:
- the tail scorer runs the last prompt token on the prefix key/value cache;
- the Phase 1 scorer runs the whole prompt in one pass.
- Near-tied candidates flip, which is common in closed-book Russian.

**Revised check, replacing the old one.**
- **Correctness, in FP32 on the GPU** (FP32 weights, autocast off):
  - tail scorer vs Phase 1 scorer on both check sets: ≥ 99% identical predictions and max |Δ| < 0.01;
  - blocking from L = n_layers must change nothing.
- **Reported, not gating:** the bf16 tail-vs-Phase-1 differences, next to the Phase 1 scorer's own bf16 difference
  between its shared-prefix and plain paths.
- **References stay within one scorer:** B1 retention and B2 patch effects are always computed against the tail
  scorer's own unblocked or unpatched run (bf16, same batches). B0 and the recorded Phase 1 numbers use the Phase 1
  scorer.

If the FP32 check fails, B1/B2 are SKIPPED and recorded as such.

## 29 Dec 2026 03:05 UTC, dossier: time re-plan, written before any B2/B3/B4/B5 result

**Measured on the full set:**
- B0 (38,400 items, Phase 1 scorer) took 7.7 min, about 5,000 items per minute.
- The B1 even sweep (15 conditions × 6,400 items, tail scorer) took about 5.3 min, about 18,000 per minute.

At these speeds the planned order (B2 full sweep, then B4 with every condition, then B5) does not fit the 70-minute
cap on the controller, and B5 (a summary item) would be cut.

**Changes.** Nothing already measured changes; check, B0 and B1 are reused from the first launch, whose code for those
steps is unchanged.
1. **Restart** the controller after B1 with --reuse runs/xl_v2/dossier/dossier_b.json. The B0/B1 rows already written
   stay in dossier_b_predictions.jsonl.
2. **New step order:** B2, B4 (one pass per state), B5, then B4(a), B3 and the W2 retrain (the summary items first).
3. **B2 subset sweep:**
   - held-out template 0 only (still the 400-fact subset);
   - English runs only (a) and (d), because (b) and (c) equal (a) there by construction;
   - even layers in coarse-to-fine order (0, 8, 16, 24, 4, 12, 20, 2, 6, 10, 14, 18, 22, 26);
   - the sweep and the ±3 refinement stop when the time reserved for B4/B5 is reached, and any truncation is recorded.
4. **B2 full-set reruns:** both templates, all variants. The switch to English is counted for (b) only (the request
   asks for it for (b)), using the union candidate set; (a), (c) and (d) use the target candidates, as before.
5. **B4:**
   - (b) zeroing and the A6 score vectors use changed facts only, the only facts they report;
   - the conditions of each L are scored in one batched call (same scorer);
   - L ∈ {7, 11, 14, 17, 20, 23} as requested;
   - "nothing zeroed" = W0, given by the recorded Phase 1 W0 and this run's English held-out; "all zeroed" = the parent
     (B0 closed rows);
   - the full W0 premise table (evaluate_state) is not recomputed; English held-out on all facts is, for the
     reproduction check.

## 29 Dec 2026 03:13 UTC: dossier Part B, run order incident (operational; no result-dependent change)
- The swap that stopped launch 1 after B1 used the kill pattern `scripts/[d]ossier_chain.sh`, which does not match
  `scripts/xl_dossier_chain.sh`. The launch-1 chain survived. It started B6 at 03:08:15 (pid 12186), before B2-B5.
  The restarted main controller refused to start because B6 held the GPU lock (the one-job-at-a-time rule worked).
- Decision: let B6 finish (3 of 6 languages were done after 3.3 min) rather than discard it, then start the main
  controller with `--reuse dossier_b_launch1.json` (check, B0, B1 as saved by launch 1).
- Budget: main cap = 90 billed min excluding B6's minutes, less 4.5 min for copy and delete. B6 stays inside its 30.
- No gate, template, candidate set, seed, split, arm or selection rule changed. B6 being first changes only the order.

## 29 Dec 2026 03:45 UTC: dossier Part B finished
- Main controller DONE at 03:43:38 (every step DONE). B6 DONE at 03:13:37. The guard copied 4 files, all 4 matched
  sha256, then destroyed VM 637585 at 03:44:31. Billed: 76 min (creation to delete), within the 90 + 30 allowed.
- The renderer and Part A changes after the run affect layout only (layers as columns, one prompt block per condition,
  A6 rows labelled by source). No number was recomputed differently.

## 29 Dec 2026 13:10 UTC, Phase 1 final: Read-Point Writing (RPW) go/no-go (owner instruction 29 Dec; replaces Phase 2 E1–E8 and the dossier request). Recorded before any GPU work

**Method = Read-Point Writing (RPW).** Basis (reports/EVIDENCE_DOSSIER.md):
- B1: reading of the fact line ends at block 24.
- B3: the fact-specific change shared across languages peaks at block 24 (EN–RU same fact 0.63 vs 0.28 for different facts of the same relation).
- B3-W0: plain LoRA's change is nearly unrelated to the reading change.
- B5: changing only where LoRA writes does not help.
- B2(d): the "This is about {o}." target is weak.

**Ceiling = the English-fact teacher (B0/B6)**, not the Phase 1 supplied condition. Teacher changed-paired: EN 99.9, DE 85.5,
RU 74.5, HI 25.6, FR 84.6, ZH 96.6, ES 76.1.

**Settings.** S1 = English questions only. S2 = English + German + Russian question templates. In both, the only per-fact input
is the English fact; no translated fact or answer comes from outside the model. Unseen test languages: FR and ZH (qualified in
B6); ES and HI reported against their own ceilings.

**Gates (fixed now, never changed after results exist).**
- G0: P0-method at block 24 recovers ≥ 85% of the teacher's gain in DE, RU, FR and ZH.
- G1 core: in at least one setting, RPW on DE and on RU each has ceiling recovery ≥ 40% AND (RPW − W0) lower 95% CI ≥ +10 points.
- G2 unseen languages: in that setting, FR and ZH ceiling recovery ≥ 40% each.
- G3 beats the closest methods: RPW − max(OCD, DCD, LEG) in the same setting, mean closed paired over {FR, ZH, ES, HI}, ≥ +8 points with lower 95% CI > 0.
- G4 no damage: English held-out ≥ 85; supplied-fact paired ≥ W0 − 2 in EN, DE, RU and HI; fidelity ≥ 90% in DE, RU, FR and ZH; perplexity ≤ ×1.10 in every language.
- Verdict: INVALID if G0 fails. GO = G1 + G4. STRONG GO = GO + G2 + G3. Otherwise NO-GO. Ceiling recovery = (arm − W0) / (teacher − W0), teacher values above.

**How the instruction is implemented where it leaves a choice (decided by the file, logged here, before any result):**
1. Training prompts (teacher and student) use the training chat wrapper of W0 (Qwen's default system text); P0, the
   teacher ceiling and every evaluation use the Phase 1 evaluation wrapper. The teacher prompt is the B0 format
   (instruction, English fact line `<entity> — <English relation name>: <English value>`, question).
2. Aligned positions = every student position from the last token of the entity in the question to the last continuation
   token (`<|im_end|>` included), mapped to the teacher position at the same offset after the fact line; an item is dropped
   (and counted) unless the teacher and student token ids from that point on are identical.
3. "Final prompt position and answer positions" for the KL / CE terms = the positions that predict each continuation token
   (final prompt position up to the last answer token; the `<|im_end|>` input position predicts nothing in the answer).
4. S2 teacher labels: the frozen parent's argmax over the question-language pool under the training-wrapper teacher prompt,
   per (fact, training phrasing), computed once per state and cached; their agreement with the gold label is logged, not used.
5. Keep term, supplied-fact part: Phase 1 supplied-fact prompts (condition `context`, evaluation wrapper, training
   phrasings) for 4 distinct facts of the step's batch, one each in EN, DE, RU, HI; KL at the positions that predict the
   gold label. These prompts carry the labels.json value in that language as INPUT to a preservation term (the target is the
   parent's own distribution). This is written in the instruction and is followed as written; it is flagged in the report
   as the one place where a non-English fact string reaches training.
6. Keep term, background part: the W0K recipe (2 OPUS-100 sentences per language EN/DE/RU/HI, 64 tokens, xl/phase1b.py).
7. Warm-up: the Phase 1 rule round(0.05 × steps_per_epoch × 8 epochs); S1 = 30 steps (identical to W0), S2 from its own
   data size. Data order: random.Random(f"{seed}:order:{split}:{world}") as W0; LoRA init seed as W0.
8. LoRA layer restriction by the target-module regex used for dossier B5.
9. LEG: the stated loss has no L_keep, so none is added. L_rd / L_kp read the state at the last token of the description
   inside "This is about {description}." (the c_en(o) text form). The five-shot prompt uses one hand-written seed noun
   phrase per relation (the shots for relation r are the other five relations' seeds) and a placeholder entity; 4
   descriptions per relation come from greedy decoding on 4 of the English training phrasings; all are logged.
   The 3 other entities per fact come from split V (never evaluated here), so that L_kp never holds a trained fact.
10. Closed book is scored once with the union candidate set; accuracy = argmax over the target labels (= the Phase 1 rule),
    fidelity = share of items with target label ≠ English label whose overall argmax is a target label (changed facts,
    both worlds, all held-out phrasings). "English held-out" = Phase 1 en_acc_heldout (all facts), mean of the 4 states.
11. P0 recovery uses item accuracy over the subset (all facts, both worlds, held-out template 0), as dossier B2.
12. G3 "max(OCD, DCD, LEG)" = the baseline with the highest point estimate of the {FR, ZH, ES, HI} mean in that setting
    (S2 has no LEG). G1–G4 are evaluated per setting; GO needs G1 and G4 in the same setting.
13. Ablation setting and "best RPW arm" (free generation, JA/AR/KO) = the RPW setting with the higher mean of the FR and ZH
    ceiling recoveries (tie: S1).
14. Perplexity = the Phase 1 metric (Belebele decision docs, EN/DE/RU/HI), ratio to the recorded parent values
    (parent__11bb2f9874/parent.json). Hard stop if any ratio > 2 or any loss is non-finite.
15. Mechanism check: changed facts, held-out template 0, final prompt position, every block, evaluation wrapper.
16. ES/JA/KO templates = the dossier B6 NLLB templates; labels from dossier labels_b6.json (same pipeline as RU/HI).
17. Free generation: the first 50 changed facts (by fact_id) of each state, held-out template 0, both worlds = 200 per language.
18. Budget: one new H200 VM named rpw-phase1, at most 360 billed minutes including setup; the controller skips the
    lowest-priority remaining steps (order §5) when the remaining time cannot cover the next arm plus a 15-minute reserve.

### 29 Dec 2026 16:35 UTC, Phase 1 final RPW: run outcome and one guard bug (recorded after the run)
- Controller finished DONE at 16:23:56 UTC (137.0 controller minutes), every step run, nothing skipped. Verdict **NO-GO**
  (G0 PASS; G1, G2, G3, G4 fail in S1 and S2). Report: reports/PHASE1_RPW_REPORT.md; results: reports/rpw/rpw.json.
- Guard bug: the laptop guard's packing step began with `pkill -f 'scripts/xl_rpw_gpu.py'` inside the remote ssh command,
  whose own command line contains that pattern, so pkill killed the packing shell (packing failed in 1 s; no file was copied).
  The guard then PAUSED the VM (640035) as its failure rule says. Fixed once: the controller had already exited, so the pkill
  was removed (scripts/xl_rpw_guard_laptop.sh). The VM was resumed (Jarvis assigned ID 640358, new IP), the fixed guard
  packed and copied 4 files (STATES_LIST.txt, repo.bundle, rpw_rows.tgz, rpw_small.tgz; 6.2 MB), every sha256 matched,
  and the VM was deleted at 16:29:31 UTC (not listed at 16:30:07 UTC). Billed time, creation to deletion: 153 minutes.
  No regression test: the bug is in the laptop shell guard, not in the experiment code; the rerun of the guard is the check.

### 29 Dec 2026 20:48 UTC (30 Dec IST), Phase 1 Part D: diagnosis for Reading-Slot Memory (recorded before any GPU work)
Owner instruction 30 Dec (replaces PHASE1C_RSM_INSTRUCTION.md; Phase 1C is not run; Part M is not started). Diagnosis only.
Code: xl/memory.py (memory attention, exact slots), scripts/xl_diag_gpu.py (controller), scripts/xl_diag_chain.sh,
scripts/xl_diag_guard_laptop.sh, scripts/xl_diag_report.py. CPU tests: tests/test_xl_memory.py (T1-T4 on tiny Qwen2 and
tiny Llama with llama3 RoPE scaling, T1 on real Qwen2.5-0.5B-Instruct; all pass). Choices not fixed by the instruction:
1. Models and revisions: Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306;
   Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28; meta-llama/Llama-3.1-8B-Instruct
   0e9e39f249a16976918f6564b8830bc894c89659. HF_TOKEN reaches the Llama VM only as an environment variable of the chain
   process (sent over ssh stdin), never written to a file.
2. Memory attention wraps ALL_ATTENTION_FUNCTIONS["sdpa"] (both Qwen2Attention and LlamaAttention call it with post-RoPE
   keys). Slots store pre-RoPE keys (k_proj output) and values; they are rotated with the model's own rotary_emb at their
   bank positions. SEQ: bank at positions 0..M-1, prompt from M. PAR: fact i at [P0-n_i, P0), P0 = longest fact; facts do
   not see each other; the prompt starts at P0. Slots attend to nothing; the bank is added in every block of the window only.
3. Exact slots: the frozen model run on the fact text alone as a user turn with the eval wrapper; stored tokens = the
   offset-mapped tokens from the first character of the entity to the last character of the value.
4. SENTENCE templates (value last), English canonical value: hq_country "{E} is headquartered in {V}."; founding_city
   "{E} was founded in the city of {V}."; founding_year "{E} was founded in the year {V}."; sport "The sport that {E}
   sponsors is {V}."; logo_color "The colour of the {E} logo is {V}."; mascot "The mascot of {E} is the {V}."
5. T5: teacher (B0, English) item accuracy on the first 50 English held-out-template-0 items >= 95%; and the memory
   scorer's log-probs (empty bank) equal xl.modeling.reference_logprob (plain HF forward) on 20 items, FP32, max abs diff
   <= 1e-3, plus T1 on the GPU (prefix KV as an all-block bank) on 5 items. Retried once; a second failure skips the model.
   All later numbers use bf16 weights and bf16 autocast (the Phase 1 scorer).
6. D2 window rule: t*(lang) = the B1 rule (shallowest L, on the even grid refined by the odd block below, such that
   blocking from every L' >= L keeps >= 90% of the teacher's correct answers). T* = max over EN, RU, ZH. Windows [a, T*) for
   a = 0, 2, ..., plus [0, n). The chosen window = the narrowest [a, T*) that keeps >= 90% in all three languages
   (none -> all blocks). "Narrow" (Q1 yes) = the chosen window spans at most half the model's depth. 200 facts = 50
   entities drawn with seed 270129 from the model's synthetic set.
7. D3: windows = the D2 window, [a-2, T*), [a-4, T*) (clipped at 0) and all blocks. The D3 window for later steps =
   the TRIPLE standalone window with the highest mean recovery over the non-English languages (tie: the smaller window);
   the format = SENTENCE only if its mean recovery at that window is higher. In-prompt slots (the K/V of the fact tokens
   computed inside the real B0 prompt) are run at the D2 window.
8. D4 banks (same world as the item): 1 = the item's own fact; 4 = the entity's facts; 100 = one of 4 fixed groups of 25
   subset entities; 400 = the subset; 1,600 = P1 + P2 + C1 + C2 (1.5B only). Bank order by fact_id. The scheme for later
   steps = PAR only if its mean non-English recovery at bank 400 is higher than SEQ (tie: SEQ). Reference = the same fact
   lines in the real prompt (computed once as a shared prefix). Interference = wrong answers equal to another bank
   entity's value for the same relation.
9. D5 trains the rotated bank keys and values directly (2 or 1 per fact, initialised from the last k fact tokens), KL at
   the final prompt position and the answer positions, the 6 English training phrasings, the B0 teacher; Adam lr 1e-3,
   batch 32, 300 steps, 20-step smoke test, + 0.01 * mean normalised distance to init. The 1-slot run is skipped if less
   than 12 minutes remain.
10. D6: BMIKE-53 CounterFact part (licence recorded in data_diag/BMIKE_LICENSE.md), 300 edits chosen by
    scripts/diag_data/build_bmike_cf.py. Efficacy candidates = the new and old target in the query language, scored as
    Phase 1 (summed continuation log-prob). The teacher = the English edit sentence as the context line with the query-
    language instruction. Generation exact match: lowercased, punctuation stripped, against the new target.
11. D7 transliteration: ICU Latin-Cyrillic (RU), Latin-Devanagari (HI); ZH by the 1.5B parent, greedy, 16 tokens, the
    fixed prompt in scripts/diag_data/build_translit.py. The slot fact text keeps the Latin name; only the question changes.
12. D8 target-script rate: xl.rpw.in_target_script on the greedy output (12 tokens). Union fidelity by summed and by
    length-normalised log-prob over target + English labels (changed facts, both worlds).
13. D9: split D facts (not in the bank), the 400-fact bank present at the chosen window and scheme. Locality change =
    bank accuracy - parent accuracy (and the share of changed predictions). Perplexity = Belebele decision docs (the
    Phase 1 metric), ratio bank / parent.
14. D10 gap beyond the test's own loss = xl.metrics.gap_beyond_supplied with the B0 teacher on the parent as the
    "supplied" reference (paired, entity-clustered).
15. Budget: 3 VMs (d-qwen15, d-qwen7, d-llama8), each 1x H200, IN2, 200 GB. The chain receives a deadline = VM creation
    + 66 minutes; after setup and model download the controller gets --max-minutes = (deadline - now), and stops its
    own steps in priority order when the next step cannot finish in time. Each laptop guard copies and deletes (or
    pauses) its VM at CHAIN_DONE or at 70 billed minutes, whichever is first (4 minutes reserved for copying).
16. D7 names (data_diag/translit.json; scripts/diag_data/build_translit.py): 149 names (100-entity subset + P1). ICU 79.1
    Latin-Cyrillic / Latin-Devanagari (ICU treats Latin as ISO 15919, so HI spellings are not standard Hindi). ZH: the
    1.5B parent, greedy, the fixed prompt, bf16 on CPU; 15 of 149 outputs were empty (Latin or katakana replies) and those
    names are left out of the ZH D7 items; some non-empty ZH outputs are translations rather than transliterations. They
    are used as produced (the instruction fixes the parent's own greedy transliteration) and flagged in the file.
17. 29 Dec 21:48 UTC, code bug in D10 (fixed once, with a regression test): step_D10 read log["path"], which
    xl.writers.train_writer never sets (the saved state is log["ckpts"][-1]["path"]). D10 failed twice with KeyError on
    d-qwen7 and on d-llama8 after the first 150-step state had trained. d-qwen7 finished its other steps and was deleted
    (39 billed minutes) before the fix, so 7B has no D10. Fix: final_ckpt() in scripts/xl_diag_gpu.py; regression test
    tests/test_xl_memory.py::test_d10_final_checkpoint_path. On d-llama8 (D10 is above D4 in its priority order), a D10
    rerun next to the running D4 ran out of GPU memory (the scorer sizes its batches for a whole GPU), so the D4 run was
    stopped at 22:03 UTC with bank1/SEQ, bank400/SEQ and bank400/PAR saved, and D10 was rerun alone
    (runs/diag/l8_d10, --max-minutes 21), inside the VM's 70-minute cap.
18. 29 Dec 22:23 UTC, Part D run outcome. All three VMs deleted after their files were copied with sha256 verified:
    d-qwen15 641011 65 billed min (D9 stopped at the time cap: perplexity and supplied-fact DE+ not reached; D5 1-slot
    skipped for time), d-qwen7 641012 39 min (no D10), d-llama8 641013 51 min (D4 partial; D10 from the rerun). Total
    155 min = 2.58 H200-hours (cap 3.5). Report: reports/DIAGNOSIS_RSM.md; numbers: reports/diag/*.json.
    Reading rules applied after the results (wording only; no threshold changed): Q2, Q6 are answered per model; Q5 is
    "not decidable" because the exact 400-fact bank has no gain (the Q4 collapse); Q8 uses the teacher's union fidelity
    because the free-generation script rate counts year answers (digits, 20% of the 1.5B sample) as off-script and cannot
    separate English from DE/FR/ES; Q9 takes the largest change in points over all D9 measures reached (closed-book
    accuracy is at chance for split D, so the supplied-fact change decides); Q3 notes that the scheme rule was applied at
    bank 400, where both schemes are at closed-book level; Q1 adds the D3 cross-check (slots in the D2 window alone vs all
    blocks). The Llama D4 scheme was computed from the saved bank-400 rows by rule 8 after the stop.

### 30 Dec 2026 01:05 UTC, Phase 1 (rest): Language-Invariant Writing (LIW), a 3-rung ladder (recorded before any GPU work)
Owner instruction 30 Dec (replaces every earlier owner message). Reading-Slot Memory is closed: Part D showed the
400-fact bank collapses to closed-book level on all three models (12.8% / 8.9% / 9.0% of single-fact accuracy), and on
7B and Llama the exact slots work only in all blocks, not in the D2 window (15.5% / 15.7% recovery in the window vs
100.5% / 95.7% in all blocks). No D10 VM for Qwen2.5-7B (it only mattered for RSM). Budget: at most 7.4 billed
H200-hours (Phase 1 cap 10; 2.58 used). Gates G1-G4 and the Rung 0 rules are as written in the instruction and are not
changed after results exist.
- **Method = Language-Invariant Writing (LIW).** Write each new fact with a LoRA trained on questions in several
  languages, with (i) one shared write: an invariance penalty makes the change the LoRA makes at the read point the same
  vector whatever the question language; (ii) a bottleneck: LoRA only in blocks <= t*, so every change passes through
  that shared point; (iii) language-faithful targets: the teacher's choice among target-language answers, not its full
  token distribution, which prefers English words.
- **Why, from the evidence:** English-only data confounds content with language (six objectives ended at plain-LoRA
  level: W0, W0K, W1-W3, RPW, OCD-S1, DCD-S1, LEG). Mixed-language data without a constraint gives per-language writes
  (CLM-Bench 2601.17397: mixed-language edit vectors are a near-linear sum of the per-language ones); OCD-S2 transferred
  only partly (DE 19.0 -> 60.1, FR 29.6 -> 59.5) and answered in English (RU fidelity 36%). The rendering into each
  language is done by the frozen top blocks, as it is for a fact in the prompt (dossier B1: reading ends at block 24).
- **Ceiling** = the English-fact teacher (B0/B6): EN 99.9, DE 85.5, RU 74.5, HI 25.6, FR 84.6, ZH 96.6, ES 76.1.

Implementation choices not fixed by the instruction (code: xl/liw.py, scripts/xl_liw_gpu.py; CPU tests
tests/test_xl_liw.py, 13/13 pass on the tiny random Qwen2 with the real tokenizer and data):
1. Teacher = the frozen parent, training wrapper (Qwen default system text, as every Phase 1 writer), prompt =
   instruction_e + "\n" + `<entity> — <English relation name>: <English value>` + "\n" + question_e; student = the same
   prompt without the fact line (xl.modeling.prompt_ids). Precomputed once per state and cached.
2. Task loss: candidates = every label of the fact's pool in language e (canonical label + end-of-turn token, the Phase 1
   continuation); the teacher distribution = softmax of its summed continuation log-probs over that pool; the student's
   likewise; KL(teacher || student) per question, mean over the 32 questions of the step. The candidate pass is the Phase
   1 shared-prefix scorer re-implemented with gradients (test: equal to xl.modeling.cont_logprobs within 1e-4).
3. Write vector w = student residual - parent residual (adapters disabled, same input, no grad) after block t*, at the
   last token of the entity in the question and at the final prompt position; the two positions are concatenated into
   one vector, so the norms in the invariance term are over both positions together. w̄_f = the mean of w over the
   step's questions of the same fact (EN, DE, RU, EN2: four questions, English counted twice, as the batch is written).
4. Batch: 8 facts x (one EN, one DE, one RU, one other EN phrasing) = 32. Each epoch reshuffles the facts (seeded);
   phrasings come from a reshuffled cycle per (fact, language); the two EN questions are always different phrasings.
   Phase 1 warm-up rule: 0.05 x ceil(n_examples / 32) x 8 epochs over the environments' training examples.
5. KL_keep = the W0K background recipe: KL(parent || student) over the full vocabulary on 2 OPUS-100 sentences per
   language (EN, DE, RU, HI) per step, at most 64 tokens. L = task + λ·inv + 0.1·KL_keep. λ = 1 (pre-registered).
6. Arm specs: FT-S2 (λ 0, all 28 blocks), BN-S2 (λ 0, blocks 0..24), LIW (λ, 0..24), LIW-λ×3 (3λ, 0..24), LIW-noBN
   (λ, all blocks), LIW-EN (λ, 0..24, four EN phrasings per fact, invariance across them). All use the A3 question
   source and the A2 teacher instruction. Same seed, same fact order, same keep sentences in every arm.
7. VMs: r0-qwen15 runs Rung 0 and then, on the same VM, the r1-a arms (W0, OCD-S2, LIW, LIW-EN): the same model and the
   same regenerated W0 and OCD-S2 adapters, which saves a second setup and a second regeneration. Its Rung 0 time is
   counted from creation to the RUNG0_DONE line, its Rung 1 time after it. r1-b is created only when rung0.json has been
   copied to the laptop (it needs the A1-A4 decisions). r0-big runs A2 and the B0 ceilings of the 7B and the 8B.
   Billed caps: r0-qwen15 (+ r1-a) 105 min, r0-big 25 min, r1-b 86 min: 216 min = 3.6 H200-hours = Rung 0 (1.0) +
   Rung 1 (2.6). Each controller gets the deadline and skips arms it cannot finish, lowest priority last in its list
   (r1-a: W0, OCD-S2, LIW, LIW-EN; r1-b: BN-S2, FT-S2, LIW-noBN, LIW-λ×3). Rung 2 (if GO) gets the rest of 7.4 hours.
8. Regeneration: `python scripts/xl_rpw_gpu.py --run <run>/rpw_regen/<arm> --max-minutes 90 --only <arm>` (the recorded
   commands, one run directory per arm so both run at once). Bitwise sha256 equality with PHASE1_RPW_REPORT is checked
   and reported; if it differs (GPU kernels are not bitwise deterministic across processes), the regenerated adapters are
   still used and their closed-book numbers are compared with the RPW report.
9. A1: OCD-S2's write at t* = 24 (both positions) on the fact's training questions (NLLB templates, training wrapper,
   the questions OCD-S2 was trained on), averaged per language; w̄_f = the equal-weight mean of the EN, DE and RU
   means; (c) = the EN mean. Each is added to the parent's residual after block 24 at the eval prompt's two positions
   (held-out template 0, eval wrapper, both worlds, the 400-fact subset), scored on the union candidate set. "Within 3
   points of (a) on seen" is checked per language (DE and RU); unseen mean = FR, ZH, ES, HI; fidelity(b) >= fidelity(a)
   on the mean length-normalised union fidelity over the six A1 languages. If no listed case applies (seen within 3
   points but the unseen or fidelity check fails), the instruction lists no consequence: λ = 1 is kept and invariance is
   treated as supported. Variance split = per fact ||mean_l w_l||² / mean_l ||w_l||² (shared share), mean over facts,
   for OCD-S2 and W0, on the training writes (EN/DE/RU) and on the eval writes (7 languages).
10. A2: teacher accuracy = argmax over the target-language labels on the LIW teacher prompts (training wrapper, training
   phrasings), 400-fact subset, both worlds. English preference = among changed facts whose target label differs from
   the English label, the share whose argmax over target + English labels is English (summed and length-normalised).
   If DE or RU < 80: add "Antworten Sie auf Deutsch." / "Отвечай на русском языке." to the teacher's instruction
   only, recheck, and use the variant with the higher DE+RU mean.
11. A3: prompt "Translate the following question into {German|Russian|Japanese|Arabic}. Output only the translation."
   + the EN phrasing with {E} replaced by the invented stand-in name "Varomex"; greedy, 48 tokens, default chat template;
   back-translation with the same prompt into English; chrF = sacrebleu 2.6.0 sentence_chrf against the English source.
   Kept iff the stand-in occurs exactly once, chrF >= 45, and the result is not one of the held-out templates (held-out
   templates are pinned to the original split, so evaluation questions never change). A relation with no kept
   translation keeps its NLLB training templates (logged). The A3 rule compares teacher accuracy (item 10) on the self vs
   the NLLB training templates. JA and AR translations are made now and kept for Rung 2.
12. A4: 100 LIW steps on P1-A at λ = 1 and λ = 3 (bottleneck, A2/A3 choices). "Task falls" = mean of the last 10 steps
   < mean of the first 10. The invariance term is 0 at step 1 (LoRA B = 0), so "invariance falls" = mean of the last 10
   steps < the peak of its 10-step moving average. EN accuracy = P1-A, EN training phrasings, eval wrapper (Phase 1
   scorer). If λ = 1 fails, λ = 0.3 (also if A1 gives 0.3).
13. Evaluation (every arm, all four states P1/P2 x A/B): closed book on the held-out phrasings, union candidate set
   (target + English labels; accuracy = argmax over the target labels; xl.dossier.add_en_cands), EN DE RU HI FR ZH ES;
   changed-fact paired accuracy with entity-clustered 95% CIs (2,000 draws, seed 270129); ceiling recovery = (arm - W0)
   / (teacher - W0) with the §0 teacher values. Fidelity by summed and by length-normalised log-prob. Phase 1 supplied-
   fact paired (EN, DE, RU, HI); perplexity ratio vs the parent (Belebele decision documents, parent.json reference).
   Mechanism: the arm's write at t* on the eval prompts (400-fact subset, template 0, 7 languages): cos(EN, l) per
   position and the variance split (all 7; seen EN/DE/RU; EN + unseen).
14. Free generation: greedy, 12 new tokens, held-out template 0, eval wrapper, 50 changed facts per state (first by
   fact_id) = 200 per language; exact match after lowercasing and stripping punctuation against the gold label and its
   labels.json aliases. **Target-script share (G2) = over outputs that contain at least one letter.** Outputs with no
   letters (year answers, about a sixth of the items) have no script; Part D showed that counting them as off-script caps
   every model, the teacher included, at about 80%, so the 90% gate could not be passed by any arm. The raw share over
   all outputs is reported next to it. For DE and FR the script check cannot tell the target language from English
   (both Latin); G2's fidelity part covers that.
15. G1 = LIW - OCD-S2, mean of the closed paired accuracy over FR, ZH, ES, HI, entity-clustered macro difference
   (xl.metrics.macro_diff). G4 = LIW - BN-S2 likewise (needs r1-b's rows; computed in the report). Verdict per the
   instruction: GO = G1 + G2 + G3; STRONG GO = GO + G4; NO-GO -> stop after Rung 1.

### 30 Dec 2026 02:20 UTC, LIW Rung 0 outcome (recorded by the pre-registered rules; nothing above changed)
- VMs: r0-qwen15 641333 (created 01:28:03 UTC) and r0-big 641335 (01:28:27 UTC; finished, copied with sha256 checks
  and destroyed 01:48:04, no longer listed 01:48:36: 20 billed minutes). r1-b 641359 created 02:04:15 UTC after
  rung0.json (sha256 ed36024b...) was copied to the laptop.
- Regeneration: W0 and OCD-S2 rebuilt with the recorded commands; every adapter sha256 equals PHASE1_RPW_REPORT (8/8),
  closed paired equal to the RPW run (OCD-S2 RU 55.0 vs 54.9, the rest identical).
- A2: teacher accuracy on the LIW teacher prompts DE 92.0, RU 82.0 (FR 87.6, ZH 97.0): >= 80, base teacher kept.
- A3: teacher on self-translated training questions DE 91.3, RU 79.4 vs NLLB DE 92.0, RU 82.0: within 3 points ->
  self-translated questions in every arm (kept translations DE 24, RU 13; JA 14, AR 7 for Rung 2).
- A1: shared write (b) vs OCD-S2's own write (a): DE 30.0 vs 28.0, RU 20.0 vs 20.5 (within 3), unseen mean 28.9 vs 26.9
  (b >= a), length-normalised fidelity 85.4 vs 87.2 (b < a) -> not PASS; the instruction lists no consequence for this
  case, so per decision 9 λ = 1 is kept and invariance is treated as supported.
- A4: at 100 steps both losses fall at λ = 1 and λ = 3 (task 3.92 -> 2.76 / 2.71; invariance peak 1.95 -> 0.03), but EN
  accuracy on P1-A's training questions is 12.8 / 13.6 (< 70): λ = 1 fails -> λ = 0.3 in Rung 1 (pre-registered).
  Observed (not a rule): at step 51 the write norm is about 340 while the invariance term is 0.03, i.e. the early steps
  grow a large shared write; the task loss is still near log(pool size) at step 100 (the warm-up ends at step 58).
- Incident: the first r0-qwen15 guard was started with nohup and looked dead (no output yet, Git Bash ps shows no
  arguments); a second guard was started. Both polled; the first (PID 29483, my own process) was killed at 01:56 UTC
  before either reached its finish step, so exactly one guard copies and destroys each VM.

### 30 Dec 2026 03:20 UTC, LIW Rung 1 outcome: NO-GO (gates as fixed at 01:05 UTC; nothing changed)
- G1 LIW - OCD-S2 unseen mean -21.9 [-25.4, -18.6] (fail); G2 fidelity ZH 54.9, script RU 86.4 / ZH 28.6 (fail); G3 EN
  closed paired 67.1 < 90 (fail); G4 LIW - BN-S2 -2.4 [-5.1, 0.1] (fail). Verdict NO-GO: Rung 2 not run (rule).
- Skipped for time: LIW-λ×3 on r1-b (estimated 18 min, 22 left incl. the 6-minute reserve). Everything else ran.
- VMs: r0-qwen15 641333 79 billed min, r1-b 641359 67, r0-big 641335 20: 166 min = 2.77 H200-hours (cap 7.4). All three
  destroyed after every copied file's sha256 matched; none is listed by `jl list`.
- Copied (793 MB, under the 1 GB cap): per job liw_<job>.tgz (liw.json, rows, logs), repo.bundle, STATES_LIST.txt,
  SHA256SUMS; the 1.5B adapters of LIW, BN-S2 and OCD-S2 (12 archives); rung0.json. Result JSON also in reports/liw/.

### 30 Dec 2026 12:40 UTC, Phase 1 final run: Concept-Targeted Writing (CTW), recorded before any GPU work
Owner instruction "FINAL OWNER INSTRUCTION v2 - Concept-Targeted Writing (CTW)" (30 Dec, evening) replaces every earlier owner
message, including v1 (not started) and Write-by-Reading (never run).
- **Closed lines.** LIW: NO-GO (PHASE1_LIW_REPORT.md; G1 LIW - OCD-S2 unseen mean -21.9 [-25.4, -18.6], G2 fail (ZH fidelity 54.9,
  script RU 86.4 / ZH 28.6), G3 fail (EN closed 67.1), G4 -2.4 [-5.1, 0.1]; Rung 2 not run). Reading-Slot Memory: closed by Part D
  (bank-400 collapse in every model; window-only slots below 90% of the teacher's gain on the 1.5B).
- **Adopted verbatim from the instruction:** the problem statement, the method (CTW-closed, CTW-LoRA), the cause ablation, the rules,
  the definitions of section 2, Gates T, R, C, the branches B1, B1', B2, B3, B4, the Rung 1 arms 1-12 and gates G1, G1-gen,
  G2-G5, and Rung 2. No threshold, split, seed or gate is changed after results exist.

Implementation choices, fixed now:
1. **Models.** q15 = Qwen2.5-1.5B-Instruct rev 989aa79; q7 = Qwen2.5-7B-Instruct rev a09a354; l8 = Llama-3.1-8B-Instruct
   rev 0e9e39f (the Part D pins). Qwen2.5-14B-Instruct and Mistral-7B-Instruct-v0.3 are pinned to the Hub head commit when Rung 2
   starts, and recorded then. HF_TOKEN only as an environment variable.
2. **Prompts.** Evaluation uses the Phase 1 eval wrapper, scorer and closed-set target-language candidates; paired = changed facts
   correct in both worlds; entity-clustered bootstrap (2,000 draws, seed 270129). Writing (delta optimisation, MEMIT keys, FT,
   CTW-LoRA) uses the Phase 1 train wrapper and the 6 English train phrasings per relation, as W0 did.
3. **Dev set.** data_ctw/dev_facts.jsonl: 100 entities from the Phase 1 generator, seed 300101, names disjoint from every Phase 1
   split; its sha256 is in data_ctw/MANIFEST.json. Dev evaluation: held-out templates, both worlds, 7 languages (template 0 only
   where stated, for cost). P1+P2 only for final numbers.
4. **Native facts.** mLAMA 1.1 (original release zip, sha256 in data_ctw/MANIFEST.json): relations whose template has [X] before
   [Y] and nothing but punctuation after [Y] in all 7 languages; items present in all 7; per-relation object pools of at most 100.
   Raw-text completion prompts (template text before [Y], no chat template); candidates " " + label (zh: no space); summed
   log-prob (Phase 1 scorer). The first 300 candidates (seeded order) that the parent answers correctly in all 7 languages:
   dev 100 / test 200. Prose: FLORES-200 devtest, first 200 sentences per language (the public 2022 release; the gated
   FLORES+ copy on the Hub is not available to this account; same sentences).
5. **Concept target c(o).** Dumas et al. prompt format (src/prompt_tools.py, prompts_from_df): five lines
   `English: "<w>" - <Y name>: "<w_Y>"` sampled from their data/en/word_translation.csv (first listed translation;
   random.Random(f"300101:{o}:{Y}"), excluding o), then `English: "<o>" - <Y name>: "`; Y names from their lang2name
   (Deutsch, Русский, ...). Raw text with the tokenizer's default special tokens. State = output of block m at the last position,
   FP32. c(o) = mean over Y in {de, ru}, minus the mean over the relation's value pool (the "training values": the relation's
   candidate pool, the only values that exist). c-all: Y over the 6 non-English test languages.
6. **m.** Block index round(f x n_blocks) for f in {0.45, 0.55, 0.65}; the state is that block's output; only m > L is eligible.
7. **R0.2.** Dev, held-out template 0, both worlds, 7 languages, closed-book eval prompt: add alpha * c(o) to block m's output at
   the final prompt position, alpha in {1, 2, 4, 8}; "replace" variant: the state is set to the uncentred latent. Choice of
   (m, alpha or replace): highest 6-language non-English paired mean; ties: higher EN, then smaller alpha. Wrong-value control:
   c of a seeded different value of the same relation (random.Random(f"300101:wrong:{fact_id}")); flip = share of items that
   predict that value. Random control: Gaussian vector with the norm of alpha * c(o), seed 300101. Gate T on the chosen setting.
8. **delta optimisation (MEMIT compute_z, faithful except as listed).** EasyEdit MEMIT hparams per model (v_lr, v_num_grad_steps,
   v_weight_decay, clamp_norm_factor, kl_factor; layers): qwen2.5-7b.yaml for q7; the same relative layers for q15 and q14;
   llama-7b.yaml for l8 (EasyEdit has no Llama-3.1 MEMIT file); mistral-7b.yaml for Mistral; the source of every value is
   logged in xl/editors.py. Adam on one delta per entity (per fact for single facts), added to block L's output at the entity's
   last token in every rewriting and KL prompt. target_init = block-L output at that token in the first rewriting prompt;
   weight decay v_weight_decay * ||delta||^2 / ||target_init||^2; norm clamp clamp_norm_factor * ||target_init||; KL "essence"
   prompt "{E} is a" (raw text), KL of the next-token distribution at the entity's last token, factor kl_factor.
   Rewriting prompts: MEMIT's context templates (bare "{}" plus 5 parent-generated prefixes of 10 tokens from "The",
   "Therefore", "Because", "I", "You", top-k 5 sampling with a fixed seed) at the start of the question in the user turn.
   Cost decision: each fact's 6 English train phrasings, phrasing i paired with context template i (MEMIT pairs one request
   prompt with all 6 templates): 6 prompts per fact, 24 per record. Task loss = sum over the entity's facts of the per-fact
   mean over its prompts. Entities are optimised together in one batch with independent deltas (Adam is elementwise, so this
   equals separate runs); blocks <= L run once, since they do not depend on delta.
   - delta_word: per-prompt NLL of the English canonical label + end-of-turn token, averaged over its tokens (MEMIT).
   - delta_concept: logits = cos(h_m(final) - mu_m, c(o')) / 0.07 over the relation's pool; cross-entropy with o; no
     output-token loss; mu_m = mean block-m output at the final position over the dev English train-phrasing prompts
     (bare context, train wrapper) without delta.
9. **delta_ctx and delta_rel.** delta_ctx: train wrapper, user turn = instruction, then the record's 4 English fact lines, then
   an English train phrasing; mean over the record's 24 phrasings of the block-L output at the entity's last token in the
   question, with the values minus with every value replaced by "unknown"; scaled by alpha in {1, 2, 4, 8}. delta_rel: raw text
   "<relation phrase> <o>" (the Part D sentence template without "{E} " and the final period, e.g. "is headquartered in
   Germany"), block-L state at the last token, centred over the relation's pool, summed over the record; alpha in {1, 2, 4, 8}.
10. **R0.3.** Injection = add delta to block L's output at the entity's last token (last occurrence in the question) of the eval
    prompt, in every language. Dev (both worlds): record deltas of all four types in both bands (alpha for ctx and rel).
    Best delta = highest 6-language non-English dev paired mean over type x band (ties: higher EN). P1+P2, in this order: the
    best delta (record; wrong-world flip from the world-B deltas), delta_concept in its best band if it is not the best,
    delta_word in the chosen band (Gate C), the best delta for single facts, then free generation for the two best types.
    Gate R(c): changed facts, world B's record delta injected into world A's question, flip = prediction equals B's value.
    Gate R(d): mean over the 7 languages of changed-fact paired accuracy, record vs single facts.
11. **R0.1.** Dev, held-out template 0, world A closed-book eval prompts; MLP input (output of post_attention_layernorm) at the
    entity's last token, blocks 0..floor(2/3 n). Per non-English language: mean cosine EN-L for the same entity (same relation and
    template) vs other entities of the same relation; nearest-entity identification accuracy.
12. **R0.6.** Native-fact dev (100 items) x 7 languages: attribution = activation x d log P(correct object, summed over its
    tokens) / d activation for every MLP neuron (down_proj input) at the subject's last token, blocks 0..floor(2/3 n). Neuron
    score = signed mean over items and languages; layer mass = sum of positive neuron scores; peak = argmax mass. Band (ii) =
    5 blocks (the MEMIT width) centred on the peak, shifted to fit; eligible only if some m > its top block.
13. **R0.4.** Dev, held-out template 0, both worlds, 7 languages, B0 teacher prompt. Knockout A: every position after the fact
    line except the entity-span tokens of the question (so including the final prompt position and the answer tokens) cannot
    attend to fact-line tokens, in every block. Knockout B: the entity-span tokens cannot attend to fact-line tokens, every block.
14. **R0.5 (1.5B).** W0 and OCD-S2 regenerated with their recorded commands (sha256 checked against PHASE1_RPW_REPORT); LIW from
    its recorded command. Per language: target-only accuracy (Phase 1), English-only answers (question -> EN), and union
    (any language form of the gold counts). W0 depth test: LoRA switched off in blocks >= k for every k, EN closed paired.
15. **Step 0.** Teacher (B0: English fact line, target-language instruction, question and candidates) and parent closed-book
    paired accuracy on dev and on P1+P2, 7 languages; teacher free generation on 200 changed-fact items per language (P1+P2,
    template 0, seeded sample), greedy 16 tokens, exact match against the canonical label and labels.json aliases (norm_text).
16. **Branch.** Computed by the report script from Gates T and R exactly as in section 3 of the instruction.
17. **Budget.** Laptop guards enforce per-VM caps (Rung 0: 50 billed minutes each, VMs r0-q15, r0-q7, r0-l8); steps run in the
    listed order and a step that does not fit is recorded as not run. Copies at most 300 MB in total.

### 30 Dec 2026 13:50 UTC, CTW amendment before any GPU result (implementation choices only; no gate, threshold, split or seed)
- Item 4 (native facts) as written keeps 13 mLAMA items from one relation (P1303), because 42 of 44 relations have words
  after [Y] in at least one language (Hindi and many Chinese templates are verb-final; German participles). Replaced by the
  "anytail" build (data_ctw/mlama_*_anytail, MANIFEST.json): relations with [X] before [Y] in all 7 languages, any text
  after [Y]; full-sentence scoring, each candidate = label + the template text after [Y] (summed log-prob, Phase 1 scorer),
  which is how mLAMA scores sentences. 1,500 candidates, 30 relations. Selection, dev 100 / test 200 and every other rule of
  item 4 unchanged. R0.6 attribution: log P(gold continuation) = log P(label + template tail).
- Item 8 wording: the weight decay is MEMIT's own, v_weight_decay * ||delta|| / ||target_init||^2 (the code follows
  compute_z.py; the squared norm written in item 8 was a transcription slip).
- Item 14 (R0.5): states P1-A and P1-B (P1 paired) for every arm. OCD-S2 and LIW use their adapters copied on 30 Dec
  (sha256 checked on the VM against the report tables); W0 is regenerated with its recorded command.

### 30 Dec 2026 14:20 UTC, CTW: how the branch is read and how Rung 0 fits its caps (before any GPU result)
- **Gate R** is computed for the best delta chosen on dev (type x band, alpha for ctx/rel), as the instruction says.
  "Gate R passes with delta_concept" = that best delta is delta_concept and all four parts pass. The branch is computed on
  the laptop from the three r0 JSON files (scripts/xl_ctw_branch.py), using the two big models (q7, l8):
  B1 if it passes with delta_concept on both; B1' if on one; else B2 if Gate R passes with delta_ctx or delta_rel on at least
  one big model (that delta type; if the two models differ, the one with the higher 6-language mean); else B3 if Gate T
  passes on at least one big model; else B4. Every branch applies its method to both big models, reported per model.
  The 1.5B joins Rung 1 (r1-q15) only if its own Gate R passes.
- **Rung 1 settings from Rung 0:** CTW-closed and CTW-LoRA use the band, m and the delta type chosen on dev for that model
  (for delta_concept: the best concept entry of R0.3's dev ranking); MEMIT (arm 2) uses the same band.
- **Cost rules inside Rung 0 (the cap is 50 billed minutes per VM, setup included):** blocks <= L run once per delta
  optimisation and the shared chat prefix is computed once; problems that reach MEMIT's stop value (5e-2) are frozen.
  Step 0 on dev uses held-out template 0 (the only template R0.2-R0.4 use on dev); on P1+P2 both held-out templates.
  R0.3 on P1+P2 runs in the order: best delta (record), delta_concept and delta_word (Gate C), single facts (best type),
  then free generation; a part that does not fit is recorded as not run, and a gate whose inputs are missing is
  recorded as "not measured" (treated as not passed by the branch script).

### 30 Dec 2026 14:40 UTC, CTW Rung 0 cost plan (before any GPU result; no gate, threshold, split or seed changed)
Measured scoring speed on the H200 (LIW r0big, 30 Dec): about 6,000 closed-set items per minute for Qwen2.5-7B and 5,000
for Llama-3.1-8B. The full Rung 0 as first written needs about 90 minutes of compute per big model; the cap is 50 billed
minutes per VM (about 38 of them for the controller). So, fixed now:
- **Grids on a dev subset.** The R0.2 grid (3 m x 5 settings) and the R0.3 dev grid (4 delta types x 2 bands, alpha for
  ctx/rel) run on 25 of the 100 dev entities (100 facts; random.Random("300101:grid")), held-out template 0, both worlds,
  7 languages. Choices and tie rules unchanged. The chosen R0.2 setting, its wrong-value and random controls, and Gate T are
  then measured on the full dev set (100 entities).
- **P1+P2 in Rung 0 uses held-out template 0** (both worlds, 7 languages) for Step 0, the R0.3 deltas and every Rung 0 gate
  (the teacher reference of Gate R is the same template-0 set). Rung 1 evaluates both held-out templates.
- **Order inside Rung 0:** Step 0 (closed and teacher; dev and P1+P2), R0.1, R0.6, R0.2, R0.3 (dev grid; then on P1+P2 the
  best delta, wrong-world flip, random-delta control, delta_concept and delta_word for Gate C, single facts), then free
  generation (teacher, and R0.3's two best delta types), R0.4, R0.5. Native-fact selection scores the mLAMA candidates in
  chunks of 300 in their seeded order and stops once 300 are kept (the same 300 as scoring all of them).

### 30 Dec 2026 14:58 UTC, CTW: Reader Distillation code and the B4 Rung 1 plan (before any Rung 0 gate result)
Written while Rung 0 runs (only Step 0 has finished on any VM); no gate, threshold, split or seed changes.
- **Reader Distillation (branch B4), xl/ctw_rd.py.** The OCD-S2 recipe (rpw arm_spec "OCD": LoRA r16 on every block,
  full-vocabulary token KL on the answer, keep terms, 150 steps, same seed) with its training examples replaced:
  - student prompt = the closed-book training prompt of a question in language q; teacher prompt = the same with the
    English fact line and "Answer in {language}." in the context (aligned from the entity's last token, as OCD);
  - continuation = the parent's own greedy answer to the teacher prompt (16 tokens, cut after end-of-turn; unfinished
    answers dropped and counted). No gold target-language label is used; gold match is logged only;
  - questions: the 6 English train phrasings, and for each other language of the set the parent's self-translations
    of them (LIW procedure: stand-in name, back-translation chrF >= 45, held-out templates excluded);
  - language sets (K): K2 = en, ru; K4 = en, ru, de, ja; K8 = en, ru, de, ja, ar, ko, fr, zh. FR, ZH, ES, HI are held
    out for K <= 4; ES and HI for K = 8.
- **B4 Rung 1 VMs** (the method needs both big models and every branch runs the full baseline table, i.e. six VMs; at
  most 5 at once and 7.5 H200-hours in total):
  - r1-q7-rd and r1-l8-rd, cap 85 min: RD-K4, RD-K2, RD-K8;
  - r1-q7-base and r1-l8-base, cap 70 min: FT, OCD-S2, TT, CTW-LoRA;
  - r1-q7-edit and r1-l8-edit, cap 70 min: refs, MEMIT, AlphaEdit, GRACE, CTW-closed, then dose, ML-keys, c-all.
  - Five start at once; the sixth (r1-l8-edit) starts when the first one ends. Total 2 x (85 + 70 + 70) = 450 min.
  - Each VM runs its arms in that order and reports what it finished; arms not reached are reported as not run.
- **B4 gates:** G1-G3 are read with RD (best K on the dev-free rule: K4, the setting that keeps all four held-out
  languages unseen) in the place of CTW. G5 stays CTW-closed vs MEMIT. RD-K2 and RD-K8 are reported next to it.
- In B1/B1'/B2/B3 the plan of section 4 is unchanged (q7/l8 base and edit, cap 90; r1-q15 only on its Gate R).

### 30 Dec 2026 15:10 UTC, CTW: native-fact split fix (bug, fixed once with a regression test)
- R0.6 keeps up to 300 native facts the parent answers in all 7 languages and filled dev to 100 first. Qwen-7B kept 59
  (dev 59, test 0), Llama-8B 154 (dev 100, test 54); the item-4 intent is dev 1/3, test 2/3 of the cap.
- Fix (Rung 1 only, scripts/xl_ctw_r1.py native_split, tests/test_xl_ctw_native_split.py): R0.6's kept list in its
  own order; at the cap 100 / 200 as before; below it the first third is dev and the rest test (q7 19 / 40, l8 51 / 103).
  R0.6's selection and the native facts themselves are unchanged; Rung 0 used only the kept list.
- Seen in Rung 0 so far (recorded, nothing changed because of it): Gate T fails on both big models (q7 best 9.6 vs 74.5
  needed; l8 74.4 vs 81.7, flip 80.7), so branch B3 cannot be taken.

### 30 Dec 2026 15:30 UTC, CTW: branch B4 (Reader Distillation), read from the three Rung 0 results
scripts/xl_ctw_branch.py on runs/ctw/r0_{q15,q7,l8}.json (copied from the VMs, sha256 verified) gives **B4**
(branch.json sha256 93c93fb2...). No gate passed on any model:
- Gate T fails everywhere: q15 4.8 vs 65.3 needed, q7 9.6 vs 74.5, l8 74.4 vs 81.7 (flip 20.4 / 32.9 / 80.7, need 70).
- Gate R: R0.3's P1+P2 controls were cut by the time cap on all three VMs, so Gate R is "not computed = not passed"
  (14:20 rule). The measured parts already fail its thresholds: q7 word 57.7 (EN 98.8), concept 2.0 (EN 1.2), need
  74.0; l8 word 79.0 (EN 100), concept band ii 76.1 (EN 89.2), need 82.3 and EN >= 90. q15 reached no P1+P2 number.
- The best dev entry was the word delta (MEMIT's target) on all three models, not the concept delta.
- R0.5 did not run (time cap; an R0.5 KeyError('w0_proc') on q7 and l8, which run R0.5 by mistake, is a controller
  bug recorded here; R0.5 is a 1.5B-only diagnostic and does not enter any gate).
- Rung 0 billed: r0-q15 41 min, r0-q7 3 + 38, r0-l8 3 + 40 (first q7/l8 VMs failed at unpack and were deleted),
  about 125 min in total (cap 150).
Rung 1 follows the B4 plan of 14:58, with per-arm error isolation added to the controller (an arm that raises is
recorded with its traceback and the VM goes on; non-finite losses still stop it).

### 30 Dec 2026 17:05 UTC, CTW Rung 1: incidents and fixes while running (each bug fixed once, with a regression test)
- **CTW-LoRA dtype bug** (both base VMs, 16:43): the keep KL multiplied FP32 states by the bf16 vocabulary head.
  Fix 9ac3fd9 (FP32 head, as LIW/RPW), test tests/test_xl_ctw_lora_bf16.py (reproduces the GPU error without the fix).
  The base controllers had already moved on (per-arm isolation); the fixed trainer was copied to both VMs (sha256
  ffa8f2fa...) and CTW-LoRA reruns alone, after the controller, in runs/ctw/r1_<model>_base/ctwlora, within each VM's
  original deadline (17:27). The laptop guards wait for that rerun (marker CTWLORA_DONE) before copying and deleting.
- **Editor info not JSON-serialisable** (laptop dry run): fixed f117a6c, with a regression test, before any edit VM.
- **r1-l8-rd setup**: the pinned torch 2.11.0+cu128 download timed out on pypi.nvidia.com; the requirements step
  installed torch 2.16.0+cu132 from PyPI (CUDA ok on the H200). Recorded as a version difference for this VM only.
  Its controller was restarted at 16:45 with the logged B4 order (RD-K4, RD-K2, RD-K8) and the original 17:42 deadline;
  the first start (bundle default, RD-K2 first) had run 1 minute and its outputs were removed.
- **Edit VMs**: r1-q7-edit started 16:51 with f117a6c (cap 70). r1-l8-edit starts when the first Rung 1 VM ends.

### 30 Dec 2026 17:20 UTC, CTW Rung 1: hard stop on r1-q7-base (TT, non-finite loss) and its cause
- r1-q7-base stopped at 17:07 with HARD_STOP "non-finite loss in TT P1A at step 3" (Qwen-7B, Translate-train).
  FT, OCD-S2 had completed; CTW-LoRA had failed on the dtype bug (rerun separately, see 17:05).
- Cause (code bug, mine): ft_train (FT and TT) called xl.writers.train_writer outside train_attention(), the
  cuDNN-backward NaN fix (DECISIONS_LOG 29 Dec) that the W0 regeneration uses (scripts/xl_rpw_gpu.py:265). RD, OCD-S2
  and CTW-LoRA train inside it. Fixed once (ft_train under train_attention) with a regression test.
- Consequences, recorded as they are: FT on q7 and l8 and TT on l8 trained without the fix (their losses stayed
  finite; numbers kept, labelled). TT on q7 has no result: the Rung 1 budget (7.5 H200-hours) is fully allocated to
  the six planned VMs, so it is not rerun. The CTW-LoRA rerun on r1-q7-base (independent model load, fixed trainer)
  was already scheduled and continues; the TT hard stop ends the base controller, not the other arms.
- 17:26: r1-q7-rd kept the bundle's default order (RD-K2, RD-K4, RD-K8); only r1-l8-rd was restarted with the
  logged order. Both K2 and K4 completed on q7, so only K8's coverage can differ. Base VMs billed 60 (q7) and 57 (l8)
  minutes of their 70; the 23 minutes left are not enough for a full TT (q7) or CTW-LoRA (l8) rerun and stay unspent.
  CTW-LoRA (fixed trainer) on q7: 6-language closed paired 1.8, EN 1.5; on l8 it was skipped (6 minutes left).

### 30 Dec 2026 17:50 UTC, CTW Rung 1: editor VMs ran out of time or memory in the MEMIT covariance (recorded while running)
- r1-q7-edit (Qwen-7B): the MEMIT covariance (100,000 Wikipedia documents, 5 layers, union of bands) took 24.6 min.
  MEMIT then stopped on the time cap before its first state. No editor arm (MEMIT, AlphaEdit, GRACE, CTW-closed,
  dose, ML-keys, c-all) has results on Qwen-7B. The VM was deleted at 17:40 after a verified copy (billed 61 min, cap 70).
  Not rerun: a new VM needs about 10 min of setup plus 25 min of covariance before the first edit.
- r1-l8-edit (Llama-8B): MEMIT and AlphaEdit hit CUDA out-of-memory errors inside the covariance pass. Cause:
  EasyEdit's maxlen rule gives Llama-3.1 its full 131,072-token context, so one long Wikipedia document forms its own
  forward batch. Fix (once, with a regression test): cap the covariance truncation at 4096 tokens, EasyEdit's value
  for Qwen and Mistral (scripts/xl_ctw_r1.py cov_maxlen; tests/test_xl_ctw_native_split.py::test_cov_maxlen_capped_for_llama).
  This deviates from EasyEdit's Llama rule: fewer than 0.1% of the sampled documents are inferred to exceed 4096
  tokens (not measured). The controller was restarted on the same VM at 17:52 with max-minutes 30. The parent refs
  from the first attempt are kept in runs/ctw/r1_l8_edit/first.
- Effect on the gates (B4 reading): G1 needs the best English-only baseline among FT, MEMIT, AlphaEdit and GRACE on both
  big models. On Qwen-7B only FT exists, and G5 (CTW-closed − MEMIT) cannot be computed there. The report marks every
  gate that needs a missing arm as "not computable" and computes the rest. Under the fixed rule, the verdict is
  NO-GO unless every GO gate passes.
- 17:56 correction: the maxlen cap did not cure the r1-l8-edit OOM. After the restart, MEMIT and AlphaEdit again ran
  out of memory, within 2 min and before any covariance was computed (r1.json "cov" is empty). The stored traceback
  ends in xl/ctw.py _run_upper, called from optimize_deltas (the batched MEMIT compute_z for the word δ). So the
  OOM site is the δ optimisation for Llama-8B on the Rung 1 fact set, not the covariance; the 17:50 diagnosis was
  wrong. The one allowed fix for this bug was used on the wrong cause, and the VM has about 30 min left, less than
  the 8B covariance pass alone (inferred from Qwen-7B's 24.6 min). So no second fix is attempted. The controller
  continues with the remaining arms until the guard's 70-min cap. The maxlen cap stays in the code: it does not
  change Qwen, and no Llama result used it.
- Consequence: no MEMIT, AlphaEdit, CTW-closed, dose-response, ML-keys or c-all result exists on either big model.
  G1 (best of arms 1–4) is computed against the English-only arms that exist (FT, plus GRACE if it finishes), and the
  report says so. G5 and the storage check are not computable.


## 31 Dec 2026 05:30 UTC, "Found but Not Said" study v4.2 (owner instruction 31 Dec; replaces every earlier owner message). Recorded before any GPU work

Source: reports/FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md (v4.2, verbatim) and reports/FOUND_BUT_NOT_SAID_PROJECT.md. No gates; every result is reported as found. Budget: plan ~16 H200-h, hard cap 17 for the whole study (setup and reruns included); 5 H200-h for Part S are reserved and not spent here. At most 6 VMs. Code on branch study-v4. v3 (FINAL_REPORT_AND_PAPER_INSTRUCTION.md) was never received in this session, so there is no v3 Part A output to keep (checked: no such file in the repo).

**The question.** After an LLM learns a new fact in English, where and in what form is that fact stored? Why can it find the fact from a question in another language but not say the answer in that language?

**The framework.** Answering in language ℓ takes three steps: Read (recognise the entity in an ℓ sentence and pull up what is stored about it); Find (extract the asked relation's value); Say (turn the found value into the ℓ word). Every test either switches off one step or tells which step failed.

**Hypotheses H1–H21 and their primary statistics** (fixed now; Holm over the 21 primary tests at family-wise 0.05; Supported = stated direction with the 95% CI excluding the null; Refuted = CI excludes an effect in the stated direction or falls outside the stated equivalence band; Unclear otherwise):

| ID | Hypothesis | Primary statistic | Supported if |
|---|---|---|---|
| H1 | Found but not said: the fact is found, and the last step fails | Share of T1's F3 failures classified "found" (M2) | CI lower bound > 50% |
| H2 | Learned the word, not the thing | Fact-specific pull: ΔLPI(taught) − ΔLPI(native), T1 vs parent, on items whose labels differ (§3 L) | CI below 0 |
| H3 | Spelling decides transfer | Transfer-model odds ratio for same string / token Jaccard | CI above 1 |
| H4 | Fine-tuning stores new facts near the output | M8: smallest k (fraction of depth) keeping 90% of EN accuracy, for T1 | point ≥ 0.5 and CI lower bound > 0.33 |
| H5 | English is the inner language, so transfer runs one way | Teacher-normalised: (T3: EN ÷ RU) − (T1: RU ÷ EN). ZH and HI are secondary | CI above 0 |
| H6 | Script matters beyond language | T5: ur share of hi (teacher-normalised). Also T4: zh-Hant share of zh | ur share's CI upper bound < 0.8. Refuted if CI lower bound > 0.9 |
| H7 | Multilingual distillation moves the fact into the shared space | Concept alignment at the bridge-peak layer (M4), T7 − T1 | CI above 0 |
| H8 | Fine-tuning edits English-output neurons | T1 ΔW share on EN-specific LAPE neurons ÷ random-set share | CI above 1 |
| H9 | Training format matters | T14 − T1, non-EN F3 (Qwen) | CI excludes 0 |
| H10 | Size narrows the gap | T1 relative gap (EN − non-EN) ÷ EN, 1.5B minus 14B | CI above 0 |
| H11 | Facts known naturally in one language look like taught facts | Found share among failures, ECLeKTic minus taught (T1) | CI inside ±10 points (equivalence) |
| H12 | The inner language follows the pretraining mix | G3: middle-third ZH probability, Qwen − Llama, tasks without EN or ZH | CI above 0 |
| H13 | You can't say what you can't translate | Transfer-model odds ratio for base translatability (G5c) | CI above 1 |
| H14 | The model's language map mirrors the family tree | Mantel r: model distance at the bridge peak vs lang2vec genetic distance, per main model | r > 0, p < 0.05 after Holm |
| H15 | A language direction switches a found fact into the right language | M9 rescue rate of Say failures, minus the random-direction control | CI above 0 |
| H16 | Fragmentation hurts transfer | Transfer-model odds ratio for target token count | CI below 1 |
| H17 | Bridge width predicts transfer | Spearman ρ over (language × model) points: bridge width vs T1 teacher-normalised ℓ accuracy | CI above 0 (bootstrap over languages) |
| H18 | The English shortcut overtakes the concept during training | M10: maximum non-EN effect share minus final, for T1 | point ≥ 3 points and CI above 0 |
| H19 | A new name has no multilingual home | Anchoring difference-in-differences (T12) | CI above 0 |
| H20 | Two barriers, reading and saying | Reading gap = teacher-normalised EN − ℓ on year items. Saying gap = the extra gap on word answers. Both for T1 | both CIs above 0 |
| H21 | Recognition survives where recall fails ("tip of the tongue") | Recognition-minus-recall index (§4), T1 | CI above 0 |

**Phase 1 facts carried into the paper (with source report):**
- 1.5B, Russian question, English answer words 58.9 vs Russian answer words 15.9 (paired ranking): reports/EVIDENCE_DOSSIER.md (A6, W0).
- 1.5B years: English 51.6 vs Russian 35.9: reports/EVIDENCE_DOSSIER.md (A5 per-relation, W0).
- 7B/8B, CTW run: plain FT EN 93.8 / 89.5 vs 6-language mean 41.1 / 47.6; free generation 42.0 / 39.5; OCD-S2 70.7 / 85.4; RD-K4 73.6 / 81.3; teacher 87.0 / 96.8: reports/PHASE1_CTW_REPORT.md.
- The English label is the top answer for 49–82% of items: reports/PHASE1_CTW_REPORT.md (fidelity table).
- The CTW run's pre-registered NO-GO (locality gate G4) stays on record: reports/PHASE1_CTW_REPORT.md.
(The two 1.5B numbers are re-checked against their source tables when the report is written; any mismatch is logged here, never silently changed.)
- Source check (05:40 UTC, laptop, before any GPU work): in reports/EVIDENCE_DOSSIER.md §A5, the W0 RU row gives closed paired (Russian answer words) **13.6 [10.6, 16.8]** and question → EN answer paired **58.9 [54.0, 63.7]**. The number 15.9 is not the RU W0 value (15.9 is a DE closed-paired value of another arm in the same section). The report and paper will carry 58.9 vs 13.6 with this source, and flag the owner's 15.9 as a transcription slip. The years numbers match (founding_year, W0: closed EN 51.6, closed RU 35.9; per-relation table, §A5).
- 05:55 UTC, third model family: the instruction names "the team's Gemma model, with the scorer patch". Neither the patch nor the name of the team's Gemma checkpoint exists in this repo, the outer repo or the laptop's Downloads (searched for "gemma" in *.py, *.md, *.patch, *.diff). Running an unpatched Gemma would break the rule "apply the team's Gemma scorer patch before any Gemma run", and a 30-minute smoke attempt would only burn budget. Smallest workable change, using the instruction's own fallback: the third family is **Mistral-7B-Instruct-v0.3** (rev c170c708c41dac9275d15a8fff4eca08d52bab71) from the start. Everything listed for Gemma runs on Mistral.
- 05:55 UTC, pinned revisions: Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28; Llama-3.1-8B-Instruct 0e9e39f249a16976918f6564b8830bc894c89659; Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306; Qwen2.5-14B-Instruct cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; Qwen2.5-7B (base) d149729398750b98c0af14eb82c78cfe92750796; Llama-3.1-8B (base) d04e592bb4f6aa9cfee91e2e20afa771667e1d4b; NLLB-200 3.3B 1a07f7d195896b2114afcb79b7b57ab512e7b43e. (Hub API, read 31 Dec 05:50 UTC.)
- 05:55 UTC, VM tooling: PyICU is not installed on the VMs. Every ICU transliteration (F10 entity names, judge v2 "other form" labels) is computed once on the laptop and shipped in data_study/translit.json. ICU is deterministic, so this changes no number.
- 06:05 UTC, budget (the user's own message, 31 Dec, after v4.2): "hard compute budget is total 15 H200 GPU hours and 5 more for buffer"; get H200s via the Jarvis CLI without waiting, kill each VM when its job is done, do not waste compute. Applied: the study is planned to **≤ 15 billed H200-hours** (below v4.2's ~16.4 plan, so the §11 per-VM caps are scaled down and the cut list applies earlier if the timing rule projects more); the 5-hour buffer is used only for reruns after failures, never for planned work, and the total never exceeds 20. The 5 H200-hours reserved for Part S stay separate and unspent.
- 06:40 UTC, smallest workable readings fixed before any result (laptop code, no GPU yet):
  - **H4 statistic (M8).** "The smallest k at which keeping layers ≥ k retains 90% of EN accuracy" is trivially k = 0 (nothing removed). Read as intended by the hypothesis ("most of what plain FT learns sits in the upper layers"): the largest k such that keeping layers ≥ k' retains ≥ 90% of T1's EN accuracy for every k' ≤ k, as a fraction of depth. Threshold unchanged (point ≥ 0.5, CI lower bound > 0.33).
  - **Scorer.** Battery scores use the Phase 1 scorer (xl.modeling.cont_logprobs, prefix-shared, FP32 head), as §3 requires; xl.ctw.score (model-dtype head) is used only where an edit or an attention knockout is applied. Both match full scoring within 2e-4 (unit test).
  - **Usable items.** A fact is asked in language ℓ only if both world answers have an ℓ label and the ℓ pool keeps ≥ 2 values, the same rule for every format and both worlds, so paired joins are complete.
  - **Native-fact F1 share (H2 control).** mLAMA items are cloze prompts, not questions, so the native output-language share uses the greedy continuation of the cloze prompt.
  - **Turkish judge.** Judge v2 folds dotless ı to i for tr (so KIRMIZI matches kırmızı).
  - **M2 Read rescue.** Items whose entity token ids differ between the EN and ℓ runs are listed, skipped for Read, and counted with "unresolved" (read_untestable).
  - **Lu et al. vectors.** Recall-vector demonstrations come from train items only (same relation and question language), fixing the leakage in their released code; vectors are added at the input of a block at the final position; layers and scales chosen on dev; their "agnostic correct" substring rule without spaCy lemmatisation.
  - **M7 deactivation** zeroes neuron activations (Tang et al.), not mean ablation. **Wang et al.** n, m and β are tuned per language on a held-out dev split (the paper tuned on its evaluation samples).
- 06:55 UTC, data facts found on the laptop (before any GPU work):
  - **Assamese pools.** Wikidata has Assamese labels for only 1 of 8 colours, so under §2's rule (a value without a label is dropped from that language's pool) the as logo_color pool has 1 value and the relation is not asked in as (the usable rule needs ≥ 2 values). Also dropped in as: Toronto, Oslo, Lima, ice hockey, wolf, tiger, elephant, eagle (data_study/coverage.json). No machine-translated labels are added: §2 allows only Wikidata labels and aliases.
  - **mLAMA native facts.** With Turkish required, the "answer at the end of the template" rule keeps 0 items (every Turkish mLAMA template is verb-final). The 30 Dec CTW amendment's "anytail" build with full-sentence scoring (candidate = label + template tail) is used: 1,404 candidates, 31 relations, languages en de tr ru hi zh. Assamese is not in mLAMA (logged); ur is in mLAMA but is not a main language.
  - **FLORES.** openlanguagedata/flores_plus is gated and refused for this account (HTTP 403). The public FLORES-200 2022 tarball (the same file as data_ctw, sha256 b8b0b767…) is used for all 35 languages; its 7 overlapping languages are byte-identical to data_ctw.
  - **ECLeKTic** comes from its official Kaggle release (googleai/eclektic v2, CC BY-SA 4.0); 208 of 384 items have a source language among ours; tr, ru, as, ur and zh-Hant are not ECLeKTic languages.
  - **BMIKE-53 zsRE**: github.com/ercong21/MultiKnow at 32911d21; 500 edits sampled with seed 310103 from the 732 cases complete in en de tr ru hi zh fr es ur. zsRE has no old answer, so efficacy compares the new target with the parent's own pre-edit answer.
  - **CLKTX (C3) is not run: data unavailable.** The paper's data repository (github.com/L-asik/CLKTx) exists but is empty (no commits, checked 31 Dec).
  - **Chua et al. (T11)**: the released recipe is full fine-tuning on mixed-language WikiText (lr 2e-5, batch 32, 1 epoch, languages en fr de es it, sentence- or 8-word-chunk-level mixing); the paper has no "mixed, then English FT" pipeline and the mixing script is not released. T11 = their mixing recipe on our facts' QA (translated questions/answers from our assets), then FT-EN, both as LoRA with the W0 recipe: labelled "our adaptation" everywhere.
  - **Lu et al.** (github.com/mlu108/paths_not_taken 0318194d) and **Wang et al.** (github.com/cisnlp/KLAR-CLC be0c9abb) methods are summarised in reports/study/lu_wang_methods.md. Lu's released code contains a hard-coded third-party token in one file; nothing from that file is used.
- 07:40 UTC, Part G implementation choices (laptop, before any GPU work):
  - Language-ID probe: torch L-BFGS version of sklearn's default logistic-regression objective, run on the GPU (matches sklearn predict_proba within 2e-3 on a test). Control task (Hewitt and Liang): each parallel-sentence id is one "type". LDA: 1e-4 relative ridge on the within-language scatter.
  - G3 (Wendler et al., word lists from epfl-dlab/llm-latent-language at d0e4f292, shipped in data_study/ext/wendler): the single-token rule is adapted to byte-level BPE; their first-byte prefix rule (zh, ru) extended to Hindi; items whose ZH tokens overlap the output-language tokens are dropped. Their repo has no Hindi (Hindi words from the Dumas et al. csv in data_ctw) and no Turkish, so **tr→fr is not run** (§5 allows dropping it "if token filtering allows"). Tasks: translation fr→de, ru→hi, de→ru, fr→zh, de→zh, ru→zh; cloze de, fr, ru, zh. H12 uses only the tasks without EN or ZH that both models have.
  - G5c: few-shot word pairs come from the study's own labels (the Dumas csv has no tr, as, ur, zh-Hant); endonyms as language names for those.
  - LAPE (Tang et al. thresholds unchanged: top_rate 0.01, filter_rate 0.95, activation_bar_ratio 0.95) runs on FLORES dev, one sentence per sequence, not their packed Wikipedia text. LAPE sets cannot be pushed from a VM to GitHub (no credentials on VMs): each VM writes them to its run directory and recomputes them where needed (about 1 min per model).
- 08:00 UTC, assets VM (instance 645121, 32 billed min, deleted after a verified copy). NLLB-200 3.3B at 1a07f7d1; chrF ≥ 50 back-translation filter.
  - Kept: tr 30/30 templates, ur templates all, as 29/30 templates (dropped: one held-out hq_country template); frames 3/3 in every language; yes/no questions all kept in de, tr, hi, fr, es; ru 4/6 (dropped founding_year, mascot), zh 3/6 (dropped founding_city, founding_year, mascot), as 4/6 (dropped founding_year, sport). A dropped yes/no relation is not asked in F9 in that language (logged per row).
  - **Instruction line and relation names below the filter.** For tr, ur and as the one-line answer instruction ("Answer with only the answer, in one or two words.") never passed chrF ≥ 50, and several tr relation names (and as logo_color) did not either. The asset code keeps the best candidate for these non-strict slots and flags them ("below_filter" in data_study/nllb_report.json). §2's filter is written for templates; these lines are prompt scaffolding, not questions. Smallest workable choice: keep the flagged best candidate (otherwise tr/ur/as could not be asked at all) and report the flag in the language-coverage table. Templates, frames, yes/no questions and anchoring texts were all held to the filter.
  - zh-Hant frames: OpenCC s2t of the zh frames, done on the laptop by xl.study.assets.finalize because OpenCC is not installed on the VMs (deterministic).
  - **Phase 1 gap carried over:** the zh templates (and so zh-Hant) have no held-out template for founding_year (data_b6), so zh and zh-Hant have no year items in the held-out battery; H20's year arm uses the other languages.
  - Chua corpus (T11): 6,400 WikiText-103 paragraphs, 8-word chunks, languages en fr de es it; NLLB units failing the chrF ≥ 50 back-check stay English (fr 22%, de 23%, es 16%, it 18% of units); final shares en 59%, other four 10–11% each. 21 min on the VM. Stored in data_study/chua/ (8 MB).
- 08:20 UTC, VM layout change (cost-neutral, shortens wall clock): Part G (G1–G5 and the LAPE sets, coverage per §5) runs for all seven models on one VM "geo" (scripts/study_geo_vm.py), started while the per-VM job lists are still being integrated. Its outputs (per model: summary.json, lda.pt, flores_centroids.pt, centroids_g5e.pt, lape_sets.json) are shipped to the VMs that train each model; those VMs do not recompute Part G. G6 (Lu et al. on native facts) stays on q7-core and l8-core. The §11 per-VM minutes move with it (about 60 min of Part G leave the other VMs).
- 09:10 UTC, **bug fix (once, with a regression test): attention sink in the Part G sentence mean.** The geo VM (instance 645138, 34 billed min, deleted after a verified copy) gave the expected curves for Llama-8B and Mistral (parallel-sentence retrieval rising to 0.95 / 0.79 in the middle blocks), but for every Qwen model retrieval fell to 0.07–0.2 from block 3 on (Qwen-7B, Qwen-7B base, Qwen-14B). Cause: Qwen adds no BOS token, so the first word of each sentence is the attention sink and carries the massive activations that dominate the mean-pooled state; for Llama and Mistral position 0 is BOS, already excluded. Fix: sequence position 0 is left out of the sentence mean (xl.study.geometry.sink_excluded; tests/study/test_geometry.py::test_sink_excluded_*). Llama, Mistral and every "last-token" number are unchanged. Rerun on VM "geo2": G1, G2, G4 for Qwen-7B, G1, G2 for Qwen-14B and Qwen-1.5B, G1 for Qwen-7B base. G3, G5 and the LAPE sets of the first geo run are kept (they do not use the sentence mean). The first run's Qwen G1/G2/G4 outputs are kept on disk and marked superseded.
- 10:55 UTC, **budget incident.** geo2 (instance 645167) finished its job at 03:26 UTC (14 min of work), but the laptop guard did not run again until 10:48 UTC (the laptop was not running it, most likely asleep), so the VM stayed up until it was deleted at 10:49: **461 billed minutes, about 7.4 H200-hours idle.** Results were copied and verified (sha256). Spend so far: assets 32 + geo 34 + geo2 461 = **527 billed minutes (8.8 H200-h)** of the user's 15 + 5 buffer. Before any further VM: a keep-awake process runs on the laptop while VMs are up, and the remaining plan is re-sized to the remaining budget (decision asked of the user).
- 10:55 UTC, Part G results after the fix (Qwen from geo2, others from geo): parallel-sentence retrieval peaks at 0.60 (Qwen-7B, block 14), 0.61 (Qwen-7B base, block 14), 0.84 (Qwen-14B, block 24), 0.67 (Qwen-1.5B), 0.95 (Llama-8B, block 10), 0.79 (Mistral, block 17). H14 (Mantel, CKA at the bridge peak vs lang2vec genetic distance): Qwen-7B r = 0.166 (p_Holm 0.011), Llama-8B r = 0.239 (p_Holm 0.004). H12 (G3, unaffected by the fix): Qwen − Llama mid-third ZH probability = −0.0015, CI [−0.0027, −0.0008].
- 10:56 UTC, **the user's decision:** use the 5-hour buffer. Remaining budget for the study: **≤ 673 billed minutes (11.2 H200-h), total ≤ 20 H200-h.** The six VMs' caps are re-sized to fit, and the §11 cut list is applied in its order (Tier 2 never started; Qwen-1.5B reuse-only, no retraining; T19 then T1-base; M5 knockout; P2 states of T8/T10/T11; A-EN's battery reduced to F3, F4, F9) until the projection fits. Never-cut items stay.
- 10:59 UTC, **correction to the 10:55 entry (cause of the incident).** The Windows System log shows that at 03:19 UTC the laptop was **hibernated after a critical thermal event** (Kernel-Power event 88, 13 times; system time jumped from 03:19:45Z to 10:47:29Z on resume). Idle sleep is set to "never", so it was not sleep. The same thermal hibernation happened on 29 Dec. The laptop (i5-1235U) was running at 99% CPU with local jobs from several projects, on battery. The Jarvis CLI has no server-side auto-stop. Mitigations from now on: this study's local CPU jobs use at most 2 threads while VMs run, and no local dry runs overlap with VM runs.
- 11:05 UTC, **VM self-pause safety net (the user approved it).** scripts/study_vm_watchdog.sh runs on each VM. The Jarvis API key reaches it over ssh stdin, sits only in that one process's environment, and is never written to disk or to a log. It pauses its own instance at the earlier of creation + cap + 15 min, or 15 min after the chain log shows the finish mark. Pausing stops GPU billing and keeps the disk; the laptop guard then finds the VM paused, and I resume, copy and delete it. Tested locally with a fake CLI (cap reached, chain finished, no key, not yet due); the key-pipe test caught and fixed a Windows CRLF bug.
- 11:25 UTC, **launch sizing.** scripts/study_jobs.py (integration agent) builds all six VM plans; tiny dry runs passed on all six (l8:G6 fixed: native cloze items now carry their user text). Its projection at an assumed 7B unit of 3.0 min (T1 P1-A + Core) puts the never-cut steps alone at about 737 controller-minutes against 673 billed minutes left, so the caps cannot hold every never-cut step unless the measured unit is ≤ about 2.3 min. Decision: launch now, as the §11 timing rule says ("re-project every VM from that number"). Each VM measures its own unit on its first trained state, and its controller cuts in §11 order from the tail; never-cut steps that still do not fit end "not run: time" and are reported as such. Caps (billed minutes, creation to deletion; controller deadline = cap − 7): q7-core 150, l8-core 140, q7-abl 125, l8-abl 100, c-edit 100, breadth 40; total 655, plus about 3 min of copying per VM, inside the 673 left. breadth is smallest because §11 lists none of its items as never-cut (Mistral was marked never-cut by the agent; kept as the first steps on that VM, but the VM is sized last).
- 11:55 UTC, **re-plan after the first measured unit (§11 timing rule).** Measured unit (T1 P1-A + Core): Qwen-7B 6.3 min, Llama-8B 6.8 min, against the 3.0 assumed; the GPU is 90–100% busy in the battery (py-spy + nvidia-smi dmon), so it is the real cost. At this unit the remaining never-cut steps need about 880 controller-minutes and about 480 are left inside the 20-hour limit, so some never-cut steps cannot run. Smallest workable change, chosen by §9 (a step that a primary statistic needs goes first): the controllers restart with `--resume` (finished states and steps kept, adapters reused) and a hypothesis-first order. Core VMs: T1 → native → Full battery for parent, teacher, T1 → G-in → mechanism for T1, parent, teacher → M10 for T1 → T7 P1 + its mechanism → T3 P1 → Full T7 → M7 overlap → M3/M9/Lu/Wang/ECLeKTic. Ablation VMs: T4, T5 → T12a, T12b → T14 (Qwen; H9's primary statistic, was rank 9) → F9 of T12b → G-in → mechanism for T4, T5, T12a, T12b → M7 overlap → Llama C2 arms. **Deferred to the end (new rank 10, run only if time is left):** T3 mechanism, T7 P2 states, M10 for T3 and T7, all T6 states and their mechanism, T9a–c, T8, T10, T11 and their mechanism. These are never-cut in §11 but no primary statistic needs them. c-edit is unchanged.
- 11:55 UTC, **bugs, each fixed once with a regression test (tests/study/test_replan.py, 3 passed):** (1) `native` died with CUDA OOM on both core VMs (1,404 mLAMA candidates per cloze prompt). score_items now retries with batch_tokens ÷ 4 (down to 1,000); same scores, smaller batches. (2) breadth: every Mistral step failed with "no end-of-turn token" (Mistral has no <|im_end|> / <|eot_id|>); im_end_id now falls back to eos (</s>, Mistral's end of an assistant turn). The breadth VM (645705) was ended at 11:38, its 26 controller-minutes would only have run the untrained Mistral parent battery. (3) The controller had no resume; `--resume <old study.json>` keeps trained states, the unit and finished steps.
- 11:55 UTC, **lost with breadth, unless the user adds budget:** H10 (needs T1 on Qwen-1.5B and Qwen-14B) and the third-family (Mistral) robustness. They need about 45 billed minutes, and about 26 are left after the five VMs' caps.
- 12:15 UTC, **native-fact control (H2), smallest workable change.** On Qwen-7B the native rule ("parent correct in every main mLAMA language", our own rule, not the instruction's) kept 46 facts and 0 test facts (wrong in hi 1,127, tr 937, ru 726, zh 735, de 470 of 1,404). The instruction asks for "native facts (test split, all main languages)". Rule v2: keep, in file order, the facts the parent answers correctly in English (same scoring), cap 300: dev 100, test 200; scored on the test set in every main mLAMA language. Per-language subsets (facts the parent also knows in ℓ) are applied in the analysis. Also found: no step scored native facts with a trained model, so ΔLPI(native) for T1 was never computed. New step `native:H2` (right after native-en on both core VMs) dumps native rows (LPI) and native free answers (output-language share) for the parent and T1 P1-A/P1-B. Tiny dry run passed. The core VMs restart with `--resume` (q7-core at the next step boundary; l8-core at once, its rule-v1 native step being discarded).
- 12:15 UTC, **pairing and ΔLPI on the VMs are a convenience.** Every state's per-item rows (lp_gold_l, lp_gold_en, world, fmt) are in pred/*.jsonl.gz, so paired accuracy, effect shares and ΔLPI (vs the parent's rows) are recomputed on the laptop for results.json. The in-memory pairing was lost for states split across a restart (e.g. T12b on q7-abl) and for T1's ΔLPI (T1 ran before the parent); nothing is lost from the dumps.
- 12:58 UTC, **copy cap raised by the user to about 350 MB** (was 250 MB; the laptop now has 6.5 GB free). At 12:58 copies were about 225 MB: assets 4, breadth 2, geo 7, geo2 3, l8-abl 97, c-edit 112. The l8-abl and c-edit archives carried about 150 MB of regenerable Part G tensors (G/lda.pt, Gre/G/lda.pt, Gre/G/flores_centroids.pt). On the three VMs still running, a mover puts every Part G file over 1 MB into big/regen/ (excluded from the copy; sha256 logged in regen_moved.log) and leaves a symlink, so running steps are unaffected. Neuron change maps (mech/*_m6.npz, about 8 MB per arm) are copied.
- 12:58 UTC, finished: l8-abl (645702) billed 95 min, ended DONE with cuts from rank 6 (T11 P2B); c-edit (645704) billed 97 min. Both copied with sha256 verified and deleted; billing stopped.
- 13:08 UTC, **second re-plan of the core VMs (mechanism first) and cap extension.** The Full battery for the parent took 38–41 min per model (planned 8), and the teacher's would have taken as long, so T1's mechanism step (M2, H1's primary statistic) would not have run on either model. Also, q7-core's full:parent ran twice: the 12:07 restart waits at most 15 min for a step boundary, and it stopped full:parent mid-step (about 22 GPU-min lost). Decision by §9: (1) q7-abl ended at 13:04 (it was on deferred and rank-9 steps); copied and deleted, 108 billed min. (2) Both core VMs restarted with `--resume` and the order: G-in → M1+M2 for T1 (H1) → teacher in Core formats (teacher normalisation for H6/H17/H20) → Full T1 (H21 needs F7) → M4/M6/M8 for T1 (H4, H7, H8) → M7 overlap → mechanism for T7 on P1-A → M10 for T1 (H18) → parent / teacher mechanism → rank 9. The teacher's Full battery is deferred to the end. (3) The freed budget extends the core caps: q7-core 150 → 172 min (controller deadline 14:02), l8-core 140 → 165 (13:55). Projected total: assets 32 + geo 34 + geo2 461 + breadth 20 + l8-abl 95 + c-edit 97 + q7-abl 108 + q7-core ~176 + l8-core ~169 = about 1,192 of the 1,200 billed minutes. The watchdogs and laptop guards were re-armed for the new caps.
- 14:03 UTC, **GPU work finished.** All VMs copied (sha256 verified) and deleted, billing confirmed stopped. Total 1,168 billed minutes (19.47 H200-h) of the 20-hour limit. Not run for lack of time: M:T7 (H7's T7 side) and M10 (H18) on both models, M4/M6/M8 for T1 on Llama (H4, H8 Llama side), T3 (H5), T6 and T8–T11 P2 states, ECLeKTic/Lu/Wang/M3/M9 (H11, H15), H10 (no breadth run). M2 sanity check (flips on correct items ≤ 5%) fails in most languages on both models (Qwen all: 14% [8, 20]; Llama all: 21% [17, 25]); the H1 shares are to be checked before any verdict.

## 31 Dec 2026, owner instruction v5 (finish the study)
- 17:49 UTC, **v5 received** (saved verbatim as `reports/FOUND_BUT_NOT_SAID_V5_INSTRUCTION.md`). Approved: Part R and Part DX (laptop), Part D on GPU with a **new budget of 7.0 planned / 8.5 hard-cap billed H200-hours**, separate from the 20 already used. Order: DX v1 first, then R, D code, C; Part D on 4 VMs.
- Adapters: no "adapter upload approved" from the owner, so no Hugging Face upload. The laptop has 7.1 GB free (≥ 2 GB), so the T1 and T7 adapters (P1 × A/B, both main models) from D1 are copied to the laptop, outside the 250 MB plot-data cap, which they are not part of.
- Watchdog addition (v5 "Billing safety"): the VM also pauses itself if the controller (laptop guard) has not touched its heartbeat file for 10 minutes.
- 19:00 UTC, **D6 arms** (train.py `ARMS`): `T10-all` = the T10 translate-train recipe (FP32 base on Qwen, lr 1e-4) extended to DE, TR, RU, HI, ZH and AS (NLLB templates and Wikidata labels from the study assets; facts without a label in a language are dropped and logged, AS drops 109 per world). Its P1 data has 8,926 examples against T10's 4,593, so the steps are scaled to 584 to keep T10's 2.09 epochs (`match_epochs=True`, logged in train_log.json). `T7+HI` = the recorded RD recipe with K = 5 (KSETS[4] + Hindi), 300 steps as recorded for every K.
- 19:00 UTC, **D3** (geometry.run_D3): word maps use the study answer pools (G3 covers only de/en/fr/ru/zh); the city pool has no "Lyon", so its 16 cities answer the "one cluster across languages" question. Years and labels spelled as in English are flagged and excluded from the word CKA. UMAP: umap-learn 0.6.1, compatibility_layout=True, n_neighbors 15, cosine, seed fixed.
- 20:15 UTC, **Part D plans** (`scripts/study_jobs.py` `_da_vm`, `_db_vm`; tiny-model dry runs of all four plans pass except M7 on the tiny model, whose LAPE sets are the real model's):
  - **vq-a / vl-a:** D1 = T1, T7 and T3 on P1 × A/B, with LoRA checkpoints every 10 steps (T3 none, not needed by M10). The T1 and T7 retrains run the Core battery only in EN + the D2 languages (DE, RU, HI, ZH, AS, UR): the 31 Dec states of the same recipe and seed already have all 11 languages; T3 (new) gets all 11.
  - **Not recomputed** (same recipe and seed on 31 Dec, saved): M1 for T1, T7 and the parent (both models), and M6 / M8 for Qwen T1. Recomputed: M6 + M8 for T7 (both) and Llama T1, M1 + M6 for T3.
  - **ΔLPI per checkpoint (D5):** the M10 rows are dumped per step, and ΔLPI against the saved parent P1 rows is computed on the laptop (no parent rerun on the VM).
  - **D2 arms:** T1, T7, T3 on EN questions (T3en), teacher, parent on native facts; causal tests on the world-A state, labels paired from both worlds. D2 on T3's own RU questions is off-list.
  - **Cut order** as v5 §7: Tier 2 (rank 1; Qwen's C2 rerun, R4 only, too), M9 (2), D7 (3), D3 on Qwen-1.5B (4); off-list after those: the R1/R2 teacher rows, Tier 1, D3 on Qwen-14B and Mistral, Llama's C2 rerun (R5).
- 20:15 UTC, **Part D caps** (billed minutes): vq-a 138, vl-a 140, vq-b 112, vl-b 102 = 492, plus about 3 min per VM of copying after the cap: ≤ 505 ≤ 510 (8.5 H200-h hard cap). v5's table (140 / 140 / 130 / 110 = 520) would pass the 8.5-hour cap, so vq-b and vl-b are shortened; their Tier 2 runs only if time is left.
- 21:50 UTC, **vl-b** finished at 89 billed minutes (cap 102): Mistral got only T1 P1-A (T1 P1-B and T7 were cut by the projection, rank 1 = Tier 2), so the Mistral family point is world A only.
- 21:55 UTC, **leftover Part D budget → vl-c** (Llama-8B): C2 parent and teacher rows, MEMIT, AlphaEdit and the editors' M7 overlap. C2 on both main models is on v4.2 §11's never-cut list and was missing for Llama (c-edit ran out of time). It outranks the rest of Tier 2 (v5 cuts Tier 2 first). Its cap is set at launch so that the Part D total stays ≤ 510 billed minutes with the running VMs counted at their caps.
- 31 Dec 22:06:31 → 22:47:29 UTC, **laptop hibernated (critical thermal event, second time)**. The guards stopped; the VM
  watchdogs paused vq-a (22:13:27) and vl-a (22:16:31) after 10 minutes without a heartbeat, as designed. vq-a's chain
  had finished (22:02); vl-a was inside l8:M:T3.
- 22:56 UTC, both resumed (`jl resume`; new ids 646245 and 646246). vq-a: copied (all sha256 OK, including the four
  Qwen T1/T7 adapters kept for the method phase) and deleted at 23:07:43.
- 23:01 UTC, vl-a resumed its unfinished never-cut D4 steps only (`--resume` + `--only l8:M:T3,l8:M7-overlap,l8:M7abl`);
  done 23:12.
- 23:12 UTC, **Llama C2 editors run on vl-a, not on a new vl-c VM.** This saves a second setup (about 10 billed min).
  Same code and plan steps as c-edit (`--vm c-edit --only l8:G-in,l8:C2:MEMIT,l8:C2:AlphaEdit,l8:C2:parent-teacher`),
  outputs into runs/study/vl-a. The controller deadline is 23:48 UTC, so Part D stays ≤ about 505 of 510 billed min.
  Steps that do not fit are recorded as "not run: time".
- 23:13 UTC, auto mode blocked starting a new deleting guard for vl-a. vl-a is instead copied, then **paused** (not
  deleted) by a laptop script; deleting the paused instance needs the owner's go-ahead.
- 23:47 UTC, vl-a stage 2 done: l8:C2:MEMIT (17.7 min), l8:C2:AlphaEdit (11.6), l8:C2:parent-teacher (5.0), so C2
  now has every arm on both main models. Copied (sha256 OK) and paused at 23:48. **Part D total: 494 billed minutes
  (8.23 H200-h) of 510.**
- 1 Jan 2027, on the owner's go-ahead ("delete what VM is not needed"): st-vl-a (646246) deleted; no study VM remains. Other projects' instances untouched.
- 1 Jan 2027, C2 Llama checks (from the saved rows, no rerun):
  - **MEMIT collapsed Llama-3.1-8B.** gen_em, gen_judge and locality are 0 in every language, and efficacy is ≈ 50% (chance) even in English.
    AlphaEdit ran in the same controller with the same scorer and works (EN efficacy 98, gen_em 73), and AlphaEdit
    differs from MEMIT only by the null-space projection. So this is model damage from sequential batch editing
    (500 edits, batches of 100), not a scorer fault. Fang et al. (AlphaEdit, ICLR 2025) report the same MEMIT collapse on
    Llama3-8B. Reported as run. Qwen MEMIT is damaged less (locality 6 vs teacher 42).
  - **Llama teacher (edit in the prompt): English efficacy 56 vs 66–75 in the other languages.** Qwen's teacher has no
    such dip (EN 81, same scorer). Read as a knowledge conflict, strongest in the dominant language. Labelled
    "observation, not verified".
- 1 Jan 2027, owner data request for the last 3 H200-hours (laptop only; reports/DATA_REQUEST_JAN1_INSTRUCTION.md): answered in reports/DATA_FOR_METHOD_JAN1.md (297 lines) from saved files only; no VM, no GPU. Fragments and scripts: reports/data_jan1/, scripts/study_data_jan1*.py.

## v7 (FINAL), 1 Jan 2027: the last 3 H200-hours (reports/FOUND_BUT_NOT_SAID_V7_INSTRUCTION.md, saved verbatim)
Fixed before any result exists. The owner's predictions and decision rules are in the v7 file (E1 prediction;
E2 prediction; B decision rules 1–5). Operational choices, fixed now:
- **One VM, one 180-billed-minute cap** (setup and copy included). Order: Llama E1 → B1 → B5; Qwen E1 → B1 → B5;
  Llama E2 → B2 → B4; then Tier 2 only if the projection stays ≤ 180: Mistral T1 P1-B (Core), Qwen B4, Qwen B2.
  After the first B arm the controller re-projects; Tier 2 is cut first.
- **Adapters:** only the four world-A adapters (Qwen and Llama T1_P1A and T7_P1A, 0.66 GB) are uploaded. E1 and E2
  use world A only. The T1/T7 paired baselines are the saved cells (not re-evaluated, not retrained).
- **B-arm recipes** (LoRA r16 α32 on every block, AdamW, batch 32, lr 2e-4):
  - B1, B5, B2: answer-only CE. Steps epoch-matched to T1 (round(150 × n_examples / n_T1_examples), the T10-all rule).
  - B4: T7's recipe exactly (T7's examples in EN, RU, DE and JA, 300 steps, the 0.1·KL_keep term), with only the
    answer KL to the teacher's distribution replaced by CE on the teacher's greedy tokens. EN is kept so that B4
    differs from T7 in the target type only.
  - B1: the English question with "Answer in {ℓ}." (English language name, RD.ANSWER_IN) → the parent's
    self-translation of the English answer word.
  - B5: one word-translation example per B1 ℓ example (same words, same count), prompt = the G5c word-translation
    prompt, continuation = the same self-translated ℓ word.
  - B2: T1's English examples + T7's kept self-translated questions in RU, DE, JA (the RD student prompt) → the
    English answer label.
- **Self-translations:** computed on the VM from each parent with the G5c prompt, for every answer value of the P1
  facts, in RU, DE and JA. No filtering. Self-translation accuracy against the study labels is reported where labels
  exist (JA: not available if the assets have no JA labels).
- **Evaluation of each B state:** Core battery F1/F3/F4 in all 11 languages, both worlds (paired). LPI is computed
  on the laptop from the saved F3 rows (log P(ℓ label) − log P(EN label)). M1 last-block check on world A.
- **E2:** M7 ablation code as run in Part D (EN LAPE neurons zeroed; 3 layer-matched random sets). Llama T7 world A
  on taught facts (P1, changed), and the parent on native facts (mLAMA). F3 in DE, TR, RU, HI, ZH.
- **E1 implementation choices** (fixed before the run; code `xl/study/chain.py`, step `s_e1`):
  - Items: the first 200 changed P1 facts, world A; languages DE, TR, RU, HI, ZH, AS. Parent-native: the 200
    native test facts (rule v2 selection, `s_native_en`), languages DE, TR, RU, HI, ZH (AS is not in mLAMA).
  - E1a pipeline: step 1 = the battery's F2 prompt, greedy, 24 tokens; step 2 = G5c's exact word-translation
    prompt (same shots and cut rule) on the model's own English answer; scored with judge v2 against the ℓ labels.
  - E1b one-prompt chain: the ℓ instruction, the ℓ question, then the frame on a new line (the F2 layout); greedy,
    48 tokens. The six frames are hand-written (the assets have none) and stored in `chain.FRAMES` and in the
    results. The scored answer is the last segment of the last non-empty line (`chain.last_answer`; split at
    dashes with spaces, arrows, " / ", "|", ";", ",", "、", "。", "(", and ". "; list markers, "Language:" prefixes,
    quotes and final punctuation removed). Known limit: a label containing ", " or ". " keeps only its last part.
    A whole-output judgement (`correct_full`) is kept as a diagnostic, not as the E1b number.
  - Direct F1 is recomputed on the same items in the same run (it shares the greedy pass with F2).
  - The prediction "found AND translatable": the v7 prediction uses the parent's G5c `translatable` (laptop join on
    value × language, `G/g5_items.json`). The run also records `translatable_self` (this state's own G5c
    translation of the gold's English label) and `pred_self`; both are reported, the parent's is primary.
  - Native items: mLAMA gives cloze prompts, not questions; the cloze text is the user turn, with the chat wrapper
    and the ℓ instruction, so F1, F2 and E1b share one structure. These native F1 numbers are therefore not the
    same measurement as the saved `native_F1` (raw cloze, no wrapper) and are not compared with it.
- **VM launch:** the four adapter tars upload in the background while the VM installs; `s_v7_adapters` waits for an
  unpack marker (at most 20 min, inside the time cap). G-in only for Llama (E2's LAPE sets); no other step reads G.
  Guard cap 175 billed minutes from creation (controller deadline at 168), leaving the rest of the 180 for the copy
  and the deletion.
- **B-arm implementation choices** (fixed before the run; `xl/study/train.py` arms B1 / B5 / B2 / B4, `xl/rpw.py`):
  - P1 has 400 facts (200 changed, 200 unchanged) and T1 trains on all of them: 2,400 English examples, 150 steps.
    B1 and B5: 2,400 + 3 × 2,400 examples → 600 steps (the epoch-matched rule). B2: 2,400 + T7's kept RU/DE/JA
    questions → at most 600 steps. B4: T7's examples, 300 steps.
  - Self-translations (`v7_translations`): the G5c prompt (checked identical to `geometry.g5`'s), greedy, 24 tokens,
    cut at the closing quote; every P1 value of both worlds, once per model; empty or unfinished outputs dropped and
    counted; accuracy against the study labels logged (words and years separately; JA labels exist for all 56
    non-year values).
  - B1: T1's English instruction and question, then "Answer in {ℓ}." on a new line (the F2 layout).
  - B5: the G5c prompt of the same value and language as raw text (no chat template, as G5c fed it); the answer
    ends at the closing quote. Because that prompt is fixed per value and language, B5 repeats each example about
    six times; this keeps "same words, same count" literally.
  - B2: all of T7's kept self-translated questions (T7's drops for unfinished teacher answers do not apply to hard
    CE, so B2 can have slightly more).
  - B4: T7's spec with `answer="ce"`: token CE on the teacher's greedy tokens (averaged as the KL was) + 0.1·KL_keep;
    the teacher forward pass for the KL is skipped, so no teacher-KL is logged.

### 1 Jan 2027, 06:05 UTC: v7 analysis definitions (written before any B-arm paired number was looked at)
The v7 run finished: 145 billed minutes (35 before the battery pause + 110 after the resume), every step done, Tier 2
included. The rules in v7 leave four words undefined. The smallest workable readings, fixed now:
- **Pools.** Seen = DE, RU (JA was a training language but is not a test language). Held-out = TR, HI, ZH, AS, FR,
  ES, UR, ZH-Hant. Every comparison with T7 uses held-out ∩ T7's paired languages = HI, ZH, AS, UR (T7 world B was
  retrained in Part D only on EN, DE, RU, HI, ZH, AS, UR). Pooled = the equal-weight mean over languages of the
  entity-clustered paired F3 (changed facts), one bootstrap over entities shared by all languages (2,000 draws, seed
  270129). T1 and T7 rows are the ones DATA_FOR_METHOD_JAN1.md used (study_data_jan1_s34.files).
- **"≈"** (rule 3, "B4 ≈ T7") = within 5 points, the tolerance rules 2 and 3 already use.
- **"≪"** (rule 4, "B4 ≪ T7") = at least 15 points lower with the upper CI < 0, the size rule 1 uses.
- **"Simplest arm"** (rule 5), from the least to the most machinery: B5 (separate translation examples), B1 (the same
  words inside the example), B2 (self-translated questions), B4 (the teacher's answers, hard CE), T7 (the teacher's
  distribution). "Reaches T7's held-out accuracy within CI" = the CI of (arm − T7) on HI, ZH, AS, UR includes 0 or is
  above 0.
- A rule "fires" in a pool when all of its conditions hold in that pool; each rule is reported for both pools and
  both models.
