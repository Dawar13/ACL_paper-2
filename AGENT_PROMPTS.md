# Copy-paste prompts for coding agents

Give the agent the whole `write-once-acl27/` folder. Each prompt is one step. Always end a step by appending to `reports/runlog.md`: command, git hash, seed, GPU-minutes, key numbers.

---

### P1.0 — Repo setup
> You are working in `repo/write-once/`. Read `PROJECT.md` and `IMPLEMENTATION_PLAN.md` (Phase 1). Create a Python env, install `requirements.txt`, run `python -m pytest -q tests/` and `python scripts/smoke_test.py`. Both must pass. Initialise git, add a `.gitignore` for `runs/ results/ data/ *.pt`, tag `phase1-start`. Do not change any gate threshold. Report what you ran and the outputs.

### P1.1 — Data
> Run Step 1.1 of `IMPLEMENTATION_PLAN.md` exactly. Generate facts (500 eval entities × 4 relations, 400 calibration entities × 4 pairs, 100 dev). Fetch labels for en,de,fr,ru,hi,ar,zh; the script must report `QID problems=0` and `missing labels=0` — fix QIDs if not (check the English label on wikidata.org). Translate templates with NLLB-200-distilled-600M; each relation must keep ≥ 2 questions per language. Build language-balanced heal and background text (disjoint, public sources, ~30k and ~20k lines). Print 5 random examples per language for a sanity check.

### P1.2 — Heal
> Run `wo.train.heal` on Qwen/Qwen2.5-0.5B-Instruct with layers 8,12,16, n_sub 256, topk 32, 3,000 steps, bf16 backbone, fp32 memory. Report heal loss curve, perplexity on held-out en and hi text vs the original model (must be within 2%), and GPU time. Stop if GPU time exceeds 0.75 h.

### P1.3 — Tune SMF writing on DEV
> Write the dev split (world A) with `wo.train.write_smf`, grid t ∈ {256,1000}, lr ∈ {1e-2,3e-2}, epochs ∈ {4,8}, stop at the first setting with English closed-set accuracy ≥ 80% (evaluate with `wo.eval.run_eval --split dev --langs en`). Record the setting in `configs/phase1.yaml`. Cap 0.75 GPU-h. If nothing reaches 80%, try 16 paraphrases, topk 64, or layers 12,16,20, and report.

### P1.4 — Write worlds
> With the chosen setting, write eval worlds A and B and calibration worlds `#0..#3` A and B. Immediately after the eval worlds are saved, write their SHA-256 and a timestamp to `reports/checksums.txt`.

### P1.5 — Gate 1
> Run `wo.eval.run_eval --langs en,de,ru,hi --conditions memory,ceiling,replay --tag vanilla --out results/gate1` (ceiling/replay may use `--limit 600`). Optionally run English-only LoRA writes of the same facts and evaluate in de/ru/hi. Summarise with `wo.eval.summarize`. Evaluate G1a–G1d exactly as written in the plan and write a short verdict with all numbers (before → after where relevant, plain words) to `reports/gate1.md`.

### P1.6 — Gate 2
> Train adapters for de,ru,hi with methods align2, writeread, combined, paired, paired_effect (1,500 steps each, rank 16, same seed). Evaluate each on the frozen eval worlds (`--conditions memory`), plus `--conditions ceiling` for paired_effect. Summarise with `--results results/gate1,results/gate2 --gate2 --baseline combined --method paired_effect`. Verify eval-world checksums are unchanged. Apply G2a–G2d and write `reports/PHASE1_DECISION.md` with GREEN / YELLOW / RED and every number.

### P2.x — Phase 2 (only after GREEN or YELLOW-fallback)
> Implement Phase 2 steps 2.1–2.6 from `IMPLEMENTATION_PLAN.md` in order. Add missing baselines: English-only LoRA writes; translate-test with NLLB (question → English → answer → target language); multilingual replay upper bound; `--shared`, `--scope key|value` runs. Keep every method matched (data, steps, rank, LR budget). Produce `reports/PHASE2.md` with the main table, 3-seed results, scaling curve 500/2,000/8,000, 1.5B result, BMIKE-53/MzsRE subset. Respect the 9 GPU-hour cap.

### P3.1 — Mechanism
> Implement the 2×2 intervention matrix (routing native/English-replay × output native/learned), row reversion of written rows vs random written rows, retrieval mass on written rows, and Δ log-prob analysis, using `wo/eval/interventions.py`. Output `reports/phase3_mech.md` and Fig 3.

### P3.2 — Ablations and robustness
> Run the ablations and robustness list in Phase 3 (objective ladder, scope, rank, layers, top-k, t, K, calibration size, effect weight; forgetting on TriviaQA/NQ subsets; transliterated names; held-out paraphrases; reverse write direction; sequential overwrite). Cap 2.5 GPU-h total. Output tables to `reports/`.

### P3.3 — Figures
> Produce Figures 1–4 and Tables 1–4 from `reports/*.json` as vector PDFs with consistent styling, 95% CIs shown. No number may be typed by hand.

### P3.4 — Paper
> Draft the paper following `PAPER_OUTLINE.md` in the ACL template. Every number must come from `reports/`. Fill the claims→evidence map and confirm each claim. Add Limitations, Ethics, reproducibility statement and the ARR checklist. Produce an anonymised code zip.
