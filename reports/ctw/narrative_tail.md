## Incidents (each bug fixed at most once, with a regression test; details in DECISIONS_LOG 30 Dec 17:05–17:56)

| when | VM | what happened | fix / decision |
|---|---|---|---|
| Rung 0 | r0-q7, r0-l8 | first VMs failed to unpack inputs | deleted, relaunched (1b155ca) |
| Rung 0 | all | step_gen KeyError; one-world summary join | fixed, with tests |
| Rung 0 | q7, l8 | R0.5 KeyError('w0_proc') (a 1.5B-only step run by mistake) | logged; no gate uses it |
| Rung 1 | base | CTW-LoRA dtype error (bf16 head) | FP32 head 9ac3fd9, test; rerun on Qwen-7B only |
| Rung 1 | edit | editor info not JSON-serialisable; covariance KeyError; AlphaEdit IndexError | f117a6c, 46d0cc1 with tests; q7-edit restarted |
| Rung 1 | r1-q7-base | **hard stop**: Translate-train non-finite loss at step 3 | cause: ft_train not under train_attention; fixed 9794ef3 with test; not rerun (budget). FT (both models) and TT (Llama) trained before the fix and stayed finite |
| Rung 1 | r1-l8-rd | pinned torch 2.11 download timed out | torch 2.16.0+cu132 from PyPI; controller restarted in B4 order |
| Rung 1 | r1-q7-edit | MEMIT covariance took 24.6 min; MEMIT stopped on time | no editor results on Qwen-7B |
| Rung 1 | r1-l8-edit | CUDA OOM in MEMIT and AlphaEdit | fix aimed at covariance maxlen (21e40b7) was the wrong cause; the OOM is in optimize_deltas. No second fix (one-fix rule) |

## Cost

| VM | job | billed min | cap | end |
|---|---|---|---|---|
| r0-q15 | Rung 0, Qwen2.5-1.5B | 41 | 60 | deleted |
| r0-q7 (two VMs) | Rung 0, Qwen-7B | 3 + 38 | 60 | deleted |
| r0-l8 (two VMs) | Rung 0, Llama-8B | 3 + 40 | 60 | deleted |
| r1-q7-base | FT, CTW-LoRA, OCD-S2, TT | 61 | 70 | deleted after verified copy |
| r1-l8-base | FT, OCD-S2, TT | 58 | 70 | deleted after verified copy |
| r1-q7-rd | RD-K4, K2, K8 | 76 | 85 | deleted after verified copy |
| r1-l8-rd | RD-K4, K2 | 72 | 85 | deleted after verified copy |
| r1-q7-edit | refs; editors (none finished) | 55 | 70 | deleted after verified copy |
| r1-l8-edit | refs, GRACE; MEMIT and AlphaEdit OOM; CTW-closed stopped on time | 71 | 70 | deleted after verified copy |
| **total** | | **518 min = 8.6 H200-hours** (Rung 0: 125; Rung 1: 393; budget 17) | | |

## Findings

1. **The concept target does not work as a write target.**
   - Adding the value's language-shared concept vector c(o) at the middle layer does not make the parent say the value
     in any language: 4.8, 9.6 and 74.4 against 65.3, 74.5 and 81.7 needed (Gate T fails on all three models).
   - A MEMIT-style entity write aimed at the concept is weaker than one aimed at the English word on every model
     (Gate C: −39, −56 and −3 points), even though the concept vectors are well shared across languages
     (same-value cosine 0.85–0.87 vs 0.32–0.54 for other values).
2. **When the fact is in the prompt, the answer is read by the question and final positions, not by the entity.**
   Blocking the question's view of the fact (knockout A) removes almost all of it: 6-language mean 2.2 on Qwen-7B and
   6.7 on Llama-8B. Blocking only the entity's view (knockout B) keeps 83.3 of 87.6 and 70.4 of 96.1. An entity-site
   write therefore copies the wrong part of in-context reading.
3. **The problem is real on 7B and 8B models.** English-only fine-tuning (FT) reaches EN 93.8 and 89.5, but only 41.1
   and 47.6 over the 6 other languages. Its answers in those languages are often in English (see the FT language
   tables: summed-score fidelity and free-generation target-script share).
4. **Distillation from the model's own in-context answers in the question's language closes most of the gap, but not
   for free.**
   - RD-K4 reaches 73.6 (Qwen-7B) and 81.3 (Llama-8B), which is 84.5% and 84.1% of the teacher on template 0.
   - It gains 32.6 and 33.6 points over FT, including on held-out FR, ZH, ES and HI.
   - It does not beat the earlier OCD-S2 recipe on Llama-8B (85.4), and more languages did not help: K = 2, 4, 8
     give 69.2 / 73.6 / 72.2 on Qwen-7B.
5. **Every LoRA arm damages unrelated knowledge far beyond the pre-registered limits.** That includes FT, OCD-S2,
   TT, RD and CTW-LoRA:
   - 8–29% of answers about unrelated synthetic entities stay unchanged (rule ≥ 95%);
   - native-fact preservation is 62–95% in the weakest language (rule ≥ 95%; only Llama RD-K2 touches 94.5);
   - prose KL and NLL ratios are within limits for all arms except TT on Llama (KL 0.1006 > 0.10).
   This decides the NO-GO, and is the main open problem for any LoRA-based writer in this setting.
6. **The editor comparison (MEMIT, AlphaEdit, CTW-closed, dose-response) was not obtained in this run** (time and
   memory incidents above). GRACE (Llama-8B only) scored 0.0: it does not generalise to held-out phrasings. G5 and the storage check are
   not computable, and G1 is effectively measured against FT.

## Edit deltas and adapters (sha256)

Every edit delta and adapter written on the VMs is listed with its sha256 in reports/ctw/delta_sha256.json. Two
edit deltas exist: q7 MEMIT_P1A (computed before MEMIT stopped on the time cap; no evaluation) and l8 storage_A (from
the storage check, which did not finish). Adapter weights were not copied (rule: no weights). Each adapter is
regenerated by `python scripts/xl_ctw_r1.py --job r1_<model>_<base|rd> --arms <ARM> --run runs/ctw/r1_<model>_<job>`
at bundle commit 9794ef3 (RD and base jobs). The copied repo.bundle files hold the exact code each VM ran.
