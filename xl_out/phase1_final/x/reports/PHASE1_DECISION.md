# Phase 1 decision: RED (G1a: fix writing first)

Run: 27 Dec 2026, one H200, 09:57 to 13:34 UTC (about 3.6 GPU-hours of the 5-hour cap). Code at git `fce0b2d` on the VM (laptop `5ee3178`). Model Qwen2.5-0.5B-Instruct, product-key memory at layers 8, 12, 16. All numbers below were recomputed from the per-fact result files; they match the draft from `wo.eval.decide`. Raw outputs: `phase1_out/` next to the repo, and `reports/` here.

## The decision in one paragraph

Writing the facts into memory broke the model. The SMF setting passed comfortably on the 400 dev facts (97.2% English accuracy) but, applied to the 2,000 eval facts, it gave 66.5% English accuracy and wrecked general language modelling: FLORES perplexity rose from 36 to about 14,900 in English and to 200,000 or more in German, Russian and Hindi. Because of this, neither the cross-lingual gap measured in Gate 1 nor the null result in Gate 2 can be read as evidence for or against the idea. Following the plan, the decision is RED with the specific instruction "fix writing first". The idea is not refuted.

## Gate 1: is the problem real?

| Check | Result | Bar | Status |
|---|---|---|---|
| G1a English accuracy from memory | 66.5% [64.7, 68.2] | >= 80% | **FAIL** |
| G1a English PCA | 47.5% [44.3, 50.9] | >= 70% | **FAIL** |
| G1b in-context ceiling | de 99.7%, ru 95.2%, hi 97.0% (en 100%) | >= 70% in 2 languages | PASS |
| G1c memory / ceiling | de 14.9%, ru 15.4%, hi 9.6% | <= 60% in 2 languages | PASS as computed, but not valid (see below) |
| G1d replay gain (signal) | de +0.8, ru +0.0, hi +1.2 points | >= 10 points | LOW |

English accuracy of 66.5% is also below the 70% deviation floor, so the deviation band did not apply.

Memory accuracy by language: de 14.9%, ru 14.7%, hi 9.3%, with PCA 1.6%, 3.1% and 0.8%. Most relations are scored among 8 or 16 candidates, so Hindi is close to chance.

**Why G1c is not valid here.** The ceilings were measured with the unwritten memory. With the written eval memory loaded, the model is damaged, and much more in German, Russian and Hindi than in English (see the cost-of-writing table). Part or all of the low cross-lingual accuracy may therefore be general damage rather than a reading problem. The comparison G1c needs is memory accuracy against the ceiling with the same written memory loaded, in each language.

## Gate 2: does the method work?

| Method | de PCA | ru PCA | hi PCA |
|---|---|---|---|
| vanilla (no adapters) | 1.6 | 3.1 | 0.8 |
| combined (strongest baseline) | 0.3 | 0.7 | 0.2 |
| paired_effect (ours) | 0.9 | 0.6 | 0.6 |

- G2a (ours >= vanilla + 20 points in 2 languages): FAIL, 0 of 3.
- G2b (ours - combined >= +8 points, CI > 0, in 2 languages): FAIL, 0 of 3 (de +0.6 [-0.1, +1.3], ru -0.1, hi +0.4).
- G2c (adapters change the ceiling by at most 2 points): FAIL for Russian (95.2% -> 88.8%, a 6.5-point drop); de -0.3, hi +1.1.
- G2d (isolation and checksums): PASS. Eval-world checksums were constant across every check, every eval run read the checksummed files, and no adapter saw eval entities.

The adapters were trained on calibration worlds written with the same damaging setting, so this null result says little about the method. The Russian ceiling drop is a separate warning: the adapters themselves can hurt the language.

## Cost of writing (record only, as requested)

Measured with eval world A loaded:

| | Original model | Healed memory | Written eval memory A |
|---|---|---|---|
| FLORES perplexity en | 36.3 | 31.6 | 14,890 |
| FLORES perplexity de | 35.4 | 29.3 | 564,955 |
| FLORES perplexity ru | 15.8 | 14.0 | 501,731 |
| FLORES perplexity hi | 5.6 | 4.9 | 227,079 |
| English in-context ceiling | | 100.0% | 56.0% overall; 61.9% when the prompt states the same world's fact as the memory |

Rows changed per memory layer (out of 65,536): dev world A [1,489, 2,035, 9,526]; eval world A [2,338, 1,384, 14,355]. Layer 16 had about 22% of its rows rewritten. The final write loss was higher at eval scale (1.04) than at dev scale (0.75).

## What worked

- Heal check, as revised: no document or paragraph overlap between heal and held-out text; FLORES perplexity after healing was 12-17% lower than the original model in all four languages.
- The in-context ceilings are high in all languages, so the model itself can answer in German, Russian and Hindi.
- The whole pipeline ran end to end with integrity checks passing (G2d).

## Why the problem was not caught earlier

Step 1.3 chose the write setting on accuracy alone, at one fifth of eval scale. Closed-set scoring only asks the model to rank the candidate answers, so it hides general damage. The damage only became visible through the cost-of-writing records that the founder asked for in decision 5.

## Proposed fix-writing round (needs a decision; nothing has been run)

1. Add a damage bar to the write-setting selection: FLORES perplexity and the in-context ceiling, both measured with the written memory loaded, in all four languages. The founder sets the thresholds.
2. Select at eval scale: a new 2,000-fact dev split built on the laptop from new entities, with no overlap with eval or calibration.
3. Try write settings that limit damage: lower learning rates (3e-3, 1e-3), fewer rows per step, a cap on how far a row may move from its healed value, and excluding rows that background text uses heavily. Some of these are method changes that need agreement from Dawar and GPT.
4. Then rerun Gate 1 with ceilings measured under the written memory in each language, and Gate 2 if Gate 1 passes.

Rough GPU cost: about 1-1.5 GPU-hours for the write grid with damage measures, and about 1.5 GPU-hours to rerun the gates. The VM is paused, with its storage (healed memories, worlds, adapters) kept.
