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
