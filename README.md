# write-once

Code for "Write Once, Read in Any Language" (ACL 2027 submission). See `../../PROJECT.md` and `../../IMPLEMENTATION_PLAN.md`.

## Install and check (CPU is enough for checks)
```bash
pip install -r requirements.txt
python -m pytest -q tests/          # unit tests, seconds
python scripts/smoke_test.py        # end-to-end on a tiny random model, minutes; prints SMOKE TEST OK
```

## Phase 1 in one go (GPU)
Data (`data/`) is built on the laptop and shipped with the repo (verify with `sha256sum -c data/SHA256SUMS`).
On the GPU VM:
```bash
bash scripts/gpu_bootstrap.sh        # venv + CUDA torch + checks, then launches scripts/phase1_gpu.py under nohup
tail -f runs/phase1_gpu.log
```
`scripts/phase1_gpu.py` runs steps 1.2-1.6 with independent jobs concurrently on one GPU (heal; the full SMF dev
grid in parallel with in-context ceilings; pre-registered selection + fallbacks; eval worlds -> checksum ->
calibration worlds; Gate-1 evals in parallel with the five interface trainings; Gate-2 evals; checksum
re-verification; `reports/PHASE1_DECISION_draft.md` via `wo.eval.decide`; the YELLOW tuning round only if needed).
It is resumable: rerun it after a failure and finished jobs are skipped. Laptop check of the orchestration:
`python scripts/phase1_gpu.py --profile smoke`. `scripts/phase1.sh` is the original sequential reference.

## What each module does
| Module | Role |
|---|---|
| `wo/data/make_facts.py` | invented entities, 6 relations, paired worlds A/B, 8 English paraphrases, splits (eval / calib pairs / dev) |
| `wo/data/fetch_labels.py` | answer labels in every language from Wikidata QIDs, with an English-label check |
| `wo/data/translate_templates.py` | NLLB question templates with placeholder and back-translation checks |
| `wo/model/memory_layer.py` | product-key memory, per-language query/output adapters, routing record/override, routing JS loss |
| `wo/model/retrofit.py` | add memory in parallel to the MLP of chosen layers; language switching |
| `wo/train/heal.py` | warm up memory on multilingual text; background slot counts |
| `wo/train/smf.py`, `write_smf.py` | Sparse Memory Finetuning (TF-IDF / KL slot selection, row-restricted Adam); world diffs |
| `wo/train/train_interfaces.py` | adapters: align2, writeread, combined, paired, paired_effect; `--shared`, `--scope key/value` |
| `wo/train/losses.py` | answer log-prob (chunked), effect matching, stability, locality |
| `wo/eval/evaluate.py`, `run_eval.py` | closed-set + generation scoring; memory / ceiling / routing-replay conditions |
| `wo/eval/interventions.py` | routing replay, row reversion, retrieval mass on written rows |
| `wo/eval/metrics.py`, `summarize.py` | PCA, stability, transfer ratio, ceiling-normalised accuracy, clustered bootstrap, Gate-2 paired diffs |
| `wo/utils/snapshot.py` | checksums, world diffs, load/capture/revert |

## Rules
- Evaluation facts and memories are never used to train interfaces. Checksums prove it.
- Every run is logged in `reports/runlog.md` (command, git hash, seed, GPU time, numbers).

## Not yet implemented (Phase 2–3, see plan)
English-only LoRA writer, translate-test baseline, multilingual replay, transliterated-name condition, 2×2 intervention matrix runner, forgetting benchmarks, figures.
