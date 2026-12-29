# Phase 1 report: does knowledge written in English reach Russian and Hindi?

29 December 2026. Model: Qwen2.5-1.5B-Instruct (pinned revision). English, Russian and Hindi are the primary languages;
German is a comparison. All numbers are on the decision splits P1+P2: 200 invented entities, each written in two
conflicting worlds A and B, changed facts only, held-out question phrasings, full answer pools. "Paired" means correct in
both worlds. Intervals are entity-clustered 95% bootstrap intervals (2,000 draws, seed 270129). The full record of every
decision, logged before the result it governs, is reports/DECISIONS_LOG.md.

**Phase 1 verdict: problem GO (owner decision) / method no verdict** (every gating check fails; the multilingual-answer
rival W3 is UNDERLEARNED).

## 1. The problem

A LoRA writer (rank 16, alpha 32, lr 2e-4, step 150) learns new facts from English questions only. Here is how well
the written model answers in each language, without and with the fact written in the prompt.



In plain words:
- English learned the facts: 83.8% paired closed-book accuracy.
- Russian reaches only 13.6%, Hindi 5.0% and German 23.8%.
- With the fact supplied in the prompt, the same written models answer 84–86% in Russian and Hindi.
- So 60.2 points (Russian) and 67.1 points (Hindi) of the gap are not explained by weak Russian or Hindi, or by our test.

Open points on the premise:
- **Floor miss.** Hindi world A supplied-fact accuracy is 87.9%, below the pre-declared 90% floor. Under that floor
  rule the formal premise verdict is "no verdict"; the owner accepted the premise as established on the size of the gap.
- **World A vs world B.** Supplied-fact accuracy is 3.8–6 points lower in world A in every language. The parent model
  on the same contexts shows no difference (within 0.2 points in all four languages), so the asymmetry comes from the
  LoRA writing, not from the items.
- **Where the loss sits.** With no reader, Russian questions scored against English answer candidates reach 58.9%
  [54.0, 63.7], against 13.6% with Russian candidates. English questions scored against Russian candidates reach 14.1%.
  So for Russian most of the loss is in producing the Russian answer. For Hindi the same direction holds (24.4% vs
  5.0%), but 24.4% is still far below English, so a question-side loss remains as well.

## 2. Method 1, per-language readers: NO-GO (closed)

A small reader per target language (rank 16 at blocks 5/9/14/19) is trained on other facts in two conflicting worlds.
The baseline and "ours" were locked on the validation split before any P result.

| Arm | Russian | Hindi | Fact supplied, reader on (RU / HI) | Perplexity vs parent (RU / HI) |
|---|---|---|---|---|
| R0_none | 13.6% | 5.0% | 92.2 / 91.4 | x1.031 / x1.043 |
| R1_single | 24.0% | 6.1% | 97.2 / 77.0 | x1.065 / x1.170 |
| R2_align | 10.1% | 3.2% | 90.9 / 90.9 | x1.219 / x1.459 |
| R3_paired | 23.0% | 6.2% | 98.6 / 74.1 | x1.056 / x1.107 |
| R5_paired_effect | 22.8% | 5.2% | 98.5 / 71.1 | x1.053 / x1.121 |

| Contrast | RU/HI average (95% CI) |
|---|---|
| ours_vs_base | -0.4 [-2.1, +1.2] |
| ours_vs_none | +5.3 [+3.4, +7.2] |
| pairing_R3_vs_R1 | -0.4 [-2.1, +1.2] |
| effect_R5_vs_R3 | -0.6 [-1.6, +0.4] |
| align_R2_vs_none | -2.6 [-4.2, -1.1] |

Locked on V: ours = R3_paired, baseline = R1_single. Verdict: no verdict.

In plain words:
- Readers lift Russian from 13.6% to about 23–24%; Hindi barely moves.
- Training on two conflicting worlds (ours, R3) is no better than a single world (R1): −0.4 points [−2.1, +1.2].
- Alignment (R2) is worse than no reader.
- With a reader on, Hindi supplied-fact accuracy drops from 91.4% to 71–77%.

Every gating check failed. The owner closed the reader method.

A first run of this method hit a hard stop: non-finite loss after the first update. The cause was cuDNN's attention
backward returning NaN on padded batches. The fix runs training on the other attention kernels, with no steps skipped.
It has a GPU regression test that fails before the fix and passes after.

## 3. Step A, oracle patch test: INVALID (no manipulation effect)

At one layer and the final prompt position, the Russian/Hindi hidden state was replaced either by the English
question's state or by the concept vector of the correct answer.
- Neither replacement changed accuracy at any layer from 8 to 20. Russian stayed at about 10–14% even with the correct
  answer's own concept inserted.
- The manipulation did not take, so the test measured nothing; it is not evidence for or against any method.
- From this the owner set a rule: every intervention test needs a positive control showing it changes the output.

## 4. Step B, concept-anchored writing: no verdict

Every new arm uses the plain-LoRA recipe plus a keep term: 0.1 × KL(parent || writer) on 8 unrelated OPUS-100
sentences per step. The arms add:
- **W1 (ours):** 1.0 × (1 − cos(layer-14 state at the final prompt position, c(answer))), with c averaged over the
  EN/DE/RU/HI labels.
- **W2:** the same, with an English-only c.
- **W3:** answers sampled uniformly from the EN/DE/RU/HI labels.
- **W0K:** plain LoRA + keep term, the matched control.

Every arm passed a 20-step smoke test, and every training step had a finite loss and gradients. W1's smoke test was
5 steps: it started before the 20-step rule arrived, and all 600 of its steps were checked. No hard stop occurred.

| Arm | EN held-out (mean of 4 states) | Closed paired EN / DE / RU / HI | RU world A / B | HI world A / B | Supplied paired EN / RU / HI | Gap beyond eval RU / HI | RU / HI question → EN answer | Max perplexity vs parent |
|---|---|---|---|---|---|---|---|---|
| W0 plain LoRA | 89.6 | 83.8 / 23.8 / 13.6 / 5.0 | 35.0 / 36.6 | 18.1 / 17.6 | 95.8 / 85.9 / 84.1 | 60.2 / 67.1 | 58.9 / 24.4 | x1.044 |
| W0K plain + keep (control) | 88.4 | 82.8 / 18.2 / 13.9 / 3.6 | 34.5 / 38.2 | 15.8 / 16.2 | 99.5 / 92.2 / 90.8 | 61.6 / 70.4 | 52.5 / 22.5 | x1.026 |
| W1 concept, 4 languages (ours) | 85.6 | 76.9 / 15.9 / 10.6 / 5.6 | 26.0 / 35.2 | 16.2 / 18.6 | 86.5 / 54.4 / 57.1 | 34.1 / 41.9 | 62.5 / 39.6 | x1.027 |
| W2 concept, English only | 86.1 | 76.1 / 13.9 / 9.5 / 4.6 | 29.4 / 29.2 | 16.0 / 16.8 | 83.2 / 36.6 / 47.0 | 20.0 / 35.2 | 75.0 / 53.2 | x1.027 |
| W3 multilingual answers | 28.5 | 8.8 / 4.2 / 5.0 / 2.6 | 16.9 / 28.7 | 14.9 / 14.8 | 91.8 / 89.5 / 59.8 | 1.5 / -25.9 | 6.9 / 3.2 | x1.027 |

| Contrast (points) | RU/HI average (95% CI) | Russian | Hindi | Russian world A / B | Hindi world A / B |
|---|---|---|---|---|---|
| W1_concept4-W0K_keep | -0.6 [-2.6, +1.4] | -3.2 [-6.5, +0.0] | +2.0 [+0.0, +4.0] | -8.5 / -3.0 | +0.5 / +2.4 |
| W1_concept4-W3_multiling_u | +4.3 [+2.0, +6.6] | +5.6 [+2.2, +8.9] | +3.0 [+0.9, +5.4] | +9.1 / +6.5 | +1.4 / +3.9 |
| W2_concept_en-W0K_keep | -1.7 [-3.9, +0.6] | -4.4 [-7.5, -1.1] | +1.0 [-1.2, +3.2] | -5.1 / -9.0 | +0.2 / +0.5 |
| W2_concept_en-W3_multiling_u | +3.2 [+1.3, +5.4] | +4.5 [+1.8, +7.5] | +2.0 [+0.0, +4.0] | +12.5 / +0.5 | +1.1 / +2.0 |
| W3_multiling_u-W0K_keep | -4.9 [-7.2, -2.8] | -8.9 [-12.4, -5.5] | -1.0 [-3.1, +1.0] | -17.6 / -9.5 | -0.9 / -1.5 |
| W0K_keep-W0_plain | -0.6 [-2.6, +1.3] | +0.2 [-2.6, +3.0] | -1.4 [-3.4, +0.5] | -0.5 / +1.6 | -2.4 / -1.4 |
| W1_concept4-W0_plain | -1.2 [-3.5, +0.9] | -3.0 [-6.2, +0.1] | +0.6 [-1.5, +2.8] | -9.0 / -1.4 | -1.9 / +1.0 |
| W1_concept4-W2_concept_en | +1.1 [-1.1, +3.2] | +1.1 [-2.1, +4.4] | +1.0 [-0.9, +2.9] | -3.4 / +6.0 | +0.2 / +1.9 |

Contrasts (points, RU/HI average with 95% CI, each language, and per world):

| Contrast (points) | RU/HI average (95% CI) | Russian | Hindi | Russian world A / B | Hindi world A / B |
|---|---|---|---|---|---|
| W1_concept4-W0K_keep | -0.6 [-2.6, +1.4] | -3.2 [-6.5, +0.0] | +2.0 [+0.0, +4.0] | -8.5 / -3.0 | +0.5 / +2.4 |
| W1_concept4-W3_multiling_u | +4.3 [+2.0, +6.6] | +5.6 [+2.2, +8.9] | +3.0 [+0.9, +5.4] | +9.1 / +6.5 | +1.4 / +3.9 |
| W2_concept_en-W0K_keep | -1.7 [-3.9, +0.6] | -4.4 [-7.5, -1.1] | +1.0 [-1.2, +3.2] | -5.1 / -9.0 | +0.2 / +0.5 |
| W2_concept_en-W3_multiling_u | +3.2 [+1.3, +5.4] | +4.5 [+1.8, +7.5] | +2.0 [+0.0, +4.0] | +12.5 / +0.5 | +1.1 / +2.0 |
| W3_multiling_u-W0K_keep | -4.9 [-7.2, -2.8] | -8.9 [-12.4, -5.5] | -1.0 [-3.1, +1.0] | -17.6 / -9.5 | -0.9 / -1.5 |
| W0K_keep-W0_plain | -0.6 [-2.6, +1.3] | +0.2 [-2.6, +3.0] | -1.4 [-3.4, +0.5] | -0.5 / +1.6 | -2.4 / -1.4 |
| W1_concept4-W0_plain | -1.2 [-3.5, +0.9] | -3.0 [-6.2, +0.1] | +0.6 [-1.5, +2.8] | -9.0 / -1.4 | -1.9 / +1.0 |
| W1_concept4-W2_concept_en | +1.1 [-1.1, +3.2] | +1.1 [-2.1, +4.4] | +1.0 [-0.9, +2.9] | -3.4 / +6.0 | +0.2 / +1.9 |

**Verdict: no verdict.** Checks:
- **W1 − W0K ≥ 15: fails.** −0.6 [−2.6, +1.4].
- **W1 − W3 ≥ 8: fails.** +4.3 [+2.0, +6.6], measured against an UNDERLEARNED rival.
- **English held-out ≥ 80 on every W1 state: fails.** State P2A is at 74.0; the others are 91.9, 91.6 and 84.8.
- **Supplied-fact drop ≤ 2 vs W0K: fails.** English 13.0, Russian 37.9 and Hindi 33.6 points.
- **Perplexity ≤ ×1.10: passes.** Maximum ×1.027.
- **W3 is UNDERLEARNED.** English held-out averaged 28.5% over its 4 states. By the rule logged before any contrast, an
  UNDERLEARNED gating rival also means no verdict.

The positive control for the anchor passed. The anchor term fell during training, so the manipulation took:

- W1_concept4|P1A: 0.530 → 0.128
- W1_concept4|P1B: 0.538 → 0.119
- W1_concept4|P2A: 0.543 → 0.119
- W1_concept4|P2B: 0.536 → 0.115
- W2_concept_en|P1A: 0.577 → 0.164
- W2_concept_en|P1B: 0.575 → 0.149
- W2_concept_en|P2A: 0.581 → 0.139
- W2_concept_en|P2B: 0.587 → 0.143

What each reported contrast means:
- **W1 − W0K (−0.6).** Anchoring the English question's middle-layer state to the multilingual answer concept does not
  improve Russian or Hindi closed-book accuracy (Russian −3.2, Hindi +2.0).
- **W1 − W2 (+1.1, interval includes 0).** Target-language information in the concept adds nothing measurable.
- **W0K − W0 (−0.6, interval includes 0).** The keep term alone neither helps nor hurts transfer. It does raise
  supplied-fact accuracy (Russian 85.9 → 92.2, Hindi 84.1 → 90.8 paired) and lowers perplexity (max ×1.044 → ×1.026).
- **W3 − W0K (−4.9).** Training on answer words in all four languages, sampled per example, did not close the gap.
  W3 did not even learn the facts in English (28.5%), so this arm does not answer whether training the answer words
  closes the gap.
- **The anchor's side effects.** W1 and W2 cut supplied-fact accuracy sharply: Russian paired 92.2 → 54.4 (W1) and 36.6
  (W2). At the same time they raise the Russian/Hindi question → English answer diagnosis: Russian 52.5 → 62.5 (W1)
  and 75.0 (W2); Hindi 22.5 → 39.6 (W1) and 53.2 (W2). Anchoring pulls the target-language question towards the
  English answer route, but the model still does not produce the Russian or Hindi label, and it damages reading the
  fact from context. The "gap beyond the evaluation" falls for W1 (Russian 61.6 → 34.1) only because supplied-fact
  accuracy fell, not because closed-book accuracy rose.

## 5. Phase 1 verdict

**Problem GO (owner decision) / method no verdict.** Neither method family (readers; concept-anchored writing) improves
Russian or Hindi access to English-written facts beyond its matched control.

## 6. Compute used (billed GPU minutes, 1x H200, resume to pause or delete)

| Session | Billed minutes | Allowance |
|---|---|---|
| Old SMF Phase 1 (0.5B, 27 Dec) | about 216 (3.6 GPU-hours) | 5 GPU-hours |
| Gear 0a/0b on 0.5B (28 Dec) | 14 | 15 for Gear 0b |
| 1.5B profile, Stage 1, setup (28 Dec) | about 38 | 330 for 1.5B |
| Decisive run, premise + first reader attempt (29 Dec) | 30.0 | 120 for the decisive run |
| Reader fix, diagnosis, method rerun | 60.5 | 90 (inside the 120) |
| Phase 1b Step A | 13.2 | 60 |
| Phase 1b Step B (resumed 23:59:01 UTC, deleted 00:37:48 UTC) | 38.8 | 60 |
| **1.5B total** | **about 180.5** | **330** |

## 7. Open issues and limitations

- One model (Qwen2.5-1.5B-Instruct), one writer recipe (LoRA, step 150), invented facts only, closed-set ranking.
- The Hindi world-A supplied-fact floor miss (87.9%) and the world-A deficit from LoRA writing (3.8–6 points) are open.
- **W3 underlearned.** With a different answer language per example and epoch, the English held-out accuracy fell to
  17–34%. The arm used the same steps as the others (by design); whether more steps, or a fixed language per fact,
  would learn is not tested.
- W1's smoke test was 5 steps, not 20 (see section 4).
- Belebele QA retention was not measured in Step B (report-only by the owner's design fixes).
- Russian results depend on phrasing; the old Russian phrasings are kept as a robustness suite and were not run here.
- Step A is INVALID and gives no information about where the loss sits.

## 8. Phase 2 plan for this outcome (no verdict, method not reached)

**Paper: problem + diagnosis.** "New facts stay in English":
- the measured gap beyond the evaluation's own loss (60–67 points);
- the answer-side diagnosis (Russian question → English answer 58.9% vs 13.6%);
- the writer-side world asymmetry;
- two negative method results with matched controls (readers; concept-anchored writing).

Breadth needed, from ACL27_PAPER_PLAN.md section 9:
- a second writer (full fine-tuning with WiSE-FT interpolation, or the adapter writer);
- a second model, after the same parent check;
- BMIKE-53 real edits in Russian and Hindi;
- free generation with alias matching;
- the translate-test pivot (NLLB-200);
- replications T1–T3 with new seeds.

**Solution direction the W2/W3 numbers point to.** Anchoring the question side raises question → English-answer access
(Russian 52.5 → 75.0 with W2) without raising target-language answers. So the remaining loss is the final step, from the
reached concept to the target-language label.

The next method should act on the answer step, without damaging reading from context. One candidate is a W3 variant that
learns: a fixed answer language per fact, or enough steps to reach English held-out of at least 80. That would answer
whether training the answer words closes the gap. Any such method needs a positive control and a matched control, as
here.

## Files

- Laptop copy: xl_out/phase1_final/. It holds 7 compressed parquet prediction files, small.tgz (reports, result JSON,
  metrics, decisions, cost, logs, train logs, configs, split manifests, concept vectors c(o)) and SHA256SUMS; every
  file was verified.
- The repository bundle is xl_out/phase1_final/write-once_all_branches.bundle.
- No model checkpoints or adapters were copied; Phase 2 rebuilds them from the frozen recipes.
- The GPU VM (instance 637429) was deleted after every checksum matched.
