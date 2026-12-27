# Decisions log (protocol v2, branch xl-v2)

Rule (PROTOCOL_v2.md section 0): a code bug may be fixed only with a regression test and a line here, written before rerunning. No threshold, template set, candidate set, seed, split, arm list or selection rule changes after any result exists.

## 28 Dec 2026, Step 0 (laptop, CPU)
- Kit integrated on branch xl-v2: xl/, tests/test_xl.py, scripts/xl_smoke_real.py, PROTOCOL_v2.md. The kit's copies of wo/ were NOT copied: they are the older Phase 1 files. xl only imports POOLS, RELATIONS (questions and pools) and make_names from wo.data.make_facts; these were checked identical between the kit and the repo (only the unused "statements" fields differ).
- Dependencies pinned in requirements-gpu.txt: peft 0.22.0, datasets 5.2.0, pandas 2.2.3, pyarrow 27.0.0, matplotlib 3.10.0 (with torch 2.11.0, transformers 5.12.1).
- `python -m xl.run test`: 12 passed. `simulate`: ALL DECISION PATHS AS EXPECTED. `prepare --data data`: prepare OK, no asset notes, no boundary failures, model snapshot 7ae557604adf67be50417f59c2c2f167def9a775 (model_rev_match true). `stage1 --max-minutes 75` dry run: plan printed.
