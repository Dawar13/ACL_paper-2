# Experiments — full specification

All numbers are reported with entity-clustered 95% bootstrap CIs (2,000 resamples). Method comparisons use paired bootstrap on the same facts. Main metric: **paired counterfactual accuracy (PCA)** = share of changed facts answered correctly under BOTH worlds. Always report absolute accuracy next to ratios.

## Metrics
| Metric | Definition | Why |
|---|---|---|
| Accuracy (closed-set) | gold label ranks first among all pool labels by log P(label \| prompt) | robust for small models |
| Accuracy (generation) | greedy output starts with a gold label/alias (normalised; digits mapped) | free-form check |
| PCA | correct in world A AND in world B, over changed facts | rewards reading memory, not priors |
| Stability | correct in both worlds, over unchanged facts | must not flip when nothing changed |
| Transfer ratio | acc_ℓ / acc_en | cross-lingual access |
| Ceiling-normalised acc | acc_ℓ / in-context ceiling_ℓ | separates "can't read memory" from "can't do the language" |
| Δ_ℓ vs Δ_en | change in answer margin under A→B switch | effect transfer |
| Retrieval mass on written rows | Σ a_ℓj over j ∈ W | addressing |
| Forgetting | English TriviaQA/NQ subset drop; perplexity change | cost |

## Experiment 1 — Does sparse memory create a multilingual access problem?
- Write 2,000 invented facts in English via SMF (worlds A, B).
- Read in en, de, fr, ru, hi, ar, zh. Conditions: memory, in-context ceiling.
- Also English-only LoRA writes (same facts) for comparison.
- Output: Fig 1 (write × read matrix; Phase 3 adds write=hi), Table 1 row "vanilla".
- Expected (hypothesis): ceiling-normalised accuracy well below 60% for non-Latin scripts.

## Experiment 2 — What causes the failure?
| Routing | Output | Measures |
|---|---|---|
| native | native | baseline |
| English replay | native | addressing failure |
| native | learned adapter | interpretation failure |
| English replay | learned adapter | recoverable ceiling |
Plus: row reversion (written rows vs random rows), retrieval mass on written rows, ‖Δr‖, Δ log-prob.
If these interventions explain little of the gap, we report it and do not claim the mechanism.

## Experiment 3 — Main methods table (matched)
| # | Method | Answers? | Worlds per fact | Routing align | Output align | Adapters |
|---|---|---|---|---|---|---|
| 1 | English-only LoRA | – | – | – | – | – |
| 2 | Vanilla SMF (TF-IDF / KL) | – | – | – | – | none |
| 3 | Shared interface | yes | 1 | ✓ | ✓ | one for all |
| 4 | Key-only | yes | 1 | ✓ | – | query |
| 5 | Value-only | yes | 1 | – | ✓ | output |
| 6 | Two-sided alignment (LRP2-style) | no | – | ✓ | ✓ | both |
| 7 | Write-read supervision | yes | 1 | – | – | both |
| 8 | **Combined (strongest baseline)** | yes | 1 | ✓ | ✓ | both |
| 9 | Paired answer | yes | 2 | ✓ | ✓ | both |
| 10 | **Ours: paired + effect + stability** | yes | 2 | ✓ | ✓ | both |
| 11 | Translate-test (NLLB → en → NLLB) | – | – | – | – | – |
| 12 | Multilingual replay (upper bound) | facts in all langs | – | – | – | – |
| 13 | MEMIT / SLEA (known-entity subset, if time) | – | – | – | – | – |
Matched: same calibration data, steps, adapter rank, learning rate search budget.

## Experiment 4 — Retrospective access (flagship)
1. Heal (variant: without hi/ru in heal text). 2. Write eval facts (A, B) in English. 3. Freeze + checksum. 4. Train hi/ru adapters on calibration memories only. 5. Evaluate on frozen eval memories, both worlds. 6. Verify checksums.
- Multiple independent memory snapshots (3 seeds).
- Scaling: 500 / 2,000 / 8,000 stored facts with the same adapters (Fig 2).
- Adaptation data curve: calibration facts 200 / 800 / 1,600; pairs K = 1/2/4/8 (Fig 4).
- 1.5B replication.
- Real data: BMIKE-53 / MzsRE subsets.

## Robustness and side experiments (Phase 3)
- Transliterated entity names (ru, hi) vs shared spelling.
- Held-out question paraphrases.
- Reverse direction: write in Hindi, read in English/German.
- Sequential overwrite: replace world A by world B in place; reread with unchanged adapters.
- Forgetting: TriviaQA/NQ subset; multilingual perplexity; unchanged-fact stability.

## Ablations
Objective ladder · scope (key/value/both) · shared vs per-language · rank 4/16/64 · memory layers · top-k · SMF rows t · calibration pairs K · calibration size · effect weight · healing languages.

## Figures
1. Transfer matrix (write language × read language), vanilla vs ours.
2. PCA vs number of stored facts (500 → 8,000), ours vs combined vs vanilla.
3. Intervention bars: accuracy recovered by routing replay / output adapters / both.
4. Retrospective access vs adaptation data (calibration facts), hi and ru, with 95% CIs.

## Tables
1. Main results (Experiment 3) per language: accuracy, PCA, stability, transfer ratio, ceiling-normalised.
2. Retrospective access (Experiment 4): 0.5B and 1.5B; seeds.
3. Ablations.
4. Forgetting and locality.

## Statistical protocol
- Entity-clustered bootstrap CIs; paired bootstrap for method differences; Holm correction across languages for the headline claims.
- 3 seeds for the main comparison; report mean ± std across seeds and per-seed CIs.
- Pre-registered gates in `IMPLEMENTATION_PLAN.md`; any change logged with its reason in `reports/runlog.md`.
