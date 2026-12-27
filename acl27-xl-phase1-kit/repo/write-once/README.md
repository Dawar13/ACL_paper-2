# write-once

Code for "Write Once, Read in Any Language" (ACL 2027 submission). See `../../PROJECT.md` and `../../IMPLEMENTATION_PLAN.md`.

## Install and check (CPU is enough for checks)
```bash
pip install -r requirements.txt
python -m pytest -q tests/          # 7 unit tests, seconds
python scripts/smoke_test.py        # end-to-end on a tiny random model, minutes; prints SMOKE TEST OK
```

## Phase 1 in one go (GPU)
```bash
bash scripts/phase1.sh
```
Read `scripts/phase1.sh` first: step 1.3 (SMF tuning) may need a different setting before the world writes.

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
