# Message to paste into Claude Code

Read PROTOCOL_v2.md completely. It is the authority for Phase 1 and supersedes ACL_Recovery.md wherever they differ.
Use the prepared, CPU-tested kit in repo/write-once/xl/ (do not rewrite it; fix bugs only with a regression test and a
line in reports/DECISIONS_LOG.md). Work on branch xl-v2, keep the old code and reports untouched.

1. Step 0 on CPU: integrate the kit, copy the Phase 1 assets (labels.json, templates_de/ru/hi.json) into data/,
   run `python -m xl.run prepare`, `test` (12 passed), `simulate` (all paths expected), and the stage1 dry run.
2. Then on the GPU: `profile --max-minutes 10 --execute`, `stage1 --max-minutes 75 --execute`,
   `stage2 --max-minutes 30 --execute`, `stage3 --max-minutes 105 --execute`, `report`.
   Continue to the next stage ONLY if the gate is PASS. On any other status: stop, pause the VM, report.
3. Never change thresholds, splits, seeds, templates, arms or selection rules after results exist.
   One controller, one job at a time. Stage 4 is NOT authorized.
4. Report back: REPORT.md, decisions.json, the three figures, billed minutes, VM state, and separate statements for
   problem evidence, method evidence and portability evidence, with before -> after numbers in plain words.
