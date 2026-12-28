# ACL 2027 long paper — plan of record (29 Dec 2026)

**Working title:** *New Facts Stay in English: Measuring Cross-Lingual Access to Fine-Tuned Knowledge, and a Reader Trained Across Conflicting Worlds*

**Authority:** this file, plus the FINAL OWNER DECISION (28 Dec, 23:15 IST), plus `PROTOCOL_v2.md` for code conventions, seeds and statistics. Where they differ, this file wins.

**Status (29 Dec, 02:44 IST)**
- Layer 1 (the problem) is measured on Qwen2.5-1.5B-Instruct with a LoRA writer.
- Layer 3 (the method) is blocked by a reader-training bug: the loss became non-finite after the first update. No method number exists yet.

---

## 1. The problem

When you teach a multilingual LLM a new fact by fine-tuning in English, it can answer in English but mostly cannot answer the same question in other languages. It *can* answer in those languages when the fact is written in the prompt. So the knowledge was stored in a way only English can reach.

**Published evidence (others)**

| Source | Finding |
|---|---|
| Chua et al. 2024, *Crosslingual Capabilities and Knowledge Barriers in Multilingual LLMs* (arXiv 2406.16135) | After fine-tuning on English content, models still answer best in English. |
| Wang et al., PNAS 2025, *Uncovering inequalities in new knowledge learning by LLMs across languages* (arXiv 2503.04064) | GPT-4o-mini fine-tuned on new English facts: 97% in English, 19% in Zulu. |
| Gaber et al. 2026, *Why Pretraining Fails to Share Cross-Lingual Knowledge* (arXiv 2609.19291) | The same barrier appears in controlled pretraining. |
| *Probing Factual Knowledge Transfer with Training Data Interventions* (arXiv 2609.01341) | English → Persian transfer is limited. |
| MzsRE (Wang, Haddow & Birch, ACL 2024); BMIKE-53 (Nie et al., ACL 2025); *Geometric Bottlenecks* (arXiv 2611.10646) | Knowledge edits made in one language transfer poorly to others. |

**Our measurement (MEASURED, 29 Dec)**

Setup:
- Qwen2.5-1.5B-Instruct; LoRA rank 16, lr 2e-4, step 150; English questions only.
- 200 invented entities (splits P1+P2), each in two conflicting worlds A and B.
- Held-out phrasings; "paired" means correct in both worlds.

| | English | German | Russian | Hindi |
|---|---|---|---|---|
| Closed book, paired accuracy | 83.8% | 23.8% | 13.6% | 5.0% |
| Fact supplied in the prompt, paired accuracy | 95.8% | 94.9% | 85.9% | 84.1% |
| Gap beyond the evaluation's own loss* (95% CI) | — | 59.1 [54.5, 63.7] | 60.2 [55.8, 65.0] | 67.1 [62.9, 71.2] |

\* (English closed-book − target closed-book) − (English supplied − target supplied).

In plain words, the model learned the facts in English (83.8% closed book). In Russian it gets 13.6% and in Hindi 5.0%, yet the same model gets 84–86% when the fact is written in the prompt. So 60–67 points of the gap are not explained by weak Russian or Hindi, or by our test. Even German, which is close to English, gets only 23.8%.

Open items on this measurement:
- Hindi world A supplied-fact accuracy is 87.9%, below the 90% floor; this is disclosed in every table.
- World A supplied-fact accuracy is 3.8–6 points below world B in every language; this is being checked.

---

## 2. The solution

**Idea.** A small reader per target language sits on the frozen model (rank-16 residual maps at blocks {5, 9, 14, 19} of Qwen2.5-1.5B). It is trained only on *other* facts, written in two conflicting worlds A and B by the same English-only writer.

- The same Russian question must give A's answer under writer A and B's answer under writer B.
- So the reader cannot memorise answers; the only way to succeed is to read what the writer stored.
- At test time it gets new facts and new worlds it never saw, written by the same writer type (and in Phase 2 by other writer types). It is never retrained on them.

**Training objective (the contribution).** Counterfactual-world training:
- answer loss in both worlds;
- a stability term keeping unchanged facts identical across worlds;
- a locality term keeping all other outputs unchanged;
- an optional paired-effect term matching how strongly the English answer flips between worlds.

The objective is the contribution; the module is deliberately small.

**Why it should work.**
1. The fact is stored: English answers it and the supplied-fact control shows the languages work. What fails is the route from a Russian question to that stored fact.
2. Middle layers are where languages align best (Liu & Niehues, ACL 2025), and facts are attached to the subject in early-to-middle MLP layers (Geva et al., EMNLP 2023). A reader acting there can redirect the Russian question onto the English route.
3. Conflicting worlds make "read the weights" the only solution that lowers the loss. A single-world reader can lower it by memorising, which does not transfer to new facts.

**Closest work and the difference**

| Work | What it does | Difference |
|---|---|---|
| LRP2 (Xu et al., EMNLP 2023); Liu & Niehues (ACL 2025) | Align languages with projections or alignment losses on parallel text | No supervision from written knowledge, no conflicting worlds |
| MEMAT (arXiv 2502.02173) | Reusable attention corrections across edits | Edit-time method; not trained across conflicting parametric states; not tested across training methods |
| SLEA (arXiv 2612.16371) | Builds multilingual edits | Needs target-language supervision for each fact |
| MGPO (arXiv 2609.37930) | Counterfactual memory states | Trains a text-memory writer for agents, not a language reader |

---

## 3. The paper as layers (each stands if the one above falls)

| Layer | Question | Status | Value if the layers above fail |
|---|---|---|---|
| L1 Problem | Do English-written facts fail in RU/HI beyond the evaluation's own loss? | **Measured** (LoRA, 1.5B) | Measurement result |
| L1b Breadth | Other writers (full FT with WiSE-FT, adapter), second model, real edits (BMIKE-53), free generation | Phase 2 | Stronger measurement paper (Findings-level alone) |
| L2 Diagnosis | Is the failure on the question side or the answer side? (RU question → EN answer; EN question → RU answer) | Next run, no training | Mechanistic insight |
| L3 Core method | Does counterfactual-world training (R3) beat a single-world reader (R1) and alignment (R2) on unseen facts? | **Blocked by bug** | — |
| L4 Components | Effect term (R5 vs R3), shuffled/constant controls (R6/R7), distillation (R4), sites, rank, calibration size | Phase 2 | Explains the method |
| L5 Generality | LoRA-trained reader on full-FT or adapter worlds; real edits; second model; free generation | Phase 2 | Headline upgrade |

If L3 fails, L1 + L1b + L2 still form a measurement paper, and the solution can be redesigned on top of what L2 shows.

---

## 4. Baselines we must beat

| Baseline | What it is | Status |
|---|---|---|
| R0, no reader | The written model as is | Measured |
| R1, single-world reader | Same reader, same data and steps, trained on one world only (standard adapter training) | Method run |
| R2, alignment reader | Same reader trained on parallel text (Liu & Niehues 2025 / LRP2 style) | Method run |
| Translate-test pivot | NLLB-200 600M translates the question to English, the writer answers | Phase 2 |
| Supplied-fact ceiling | Fact in the prompt: 85.9% RU, 84.1% HI | Measured (reference, not a competitor) |
| Translate-and-write-all | Write every fact in every language (costs translation per fact) | Phase 2, upper reference |

---

## 5. What the results will look like

**Table 1 (problem):** writers (LoRA, full FT + WiSE-FT, adapter) × languages: closed-book paired, supplied paired, and the gap beyond the evaluation. LoRA row measured (§1).

**Table 2 (method), RU / HI paired accuracy on unseen facts (P1+P2)**

| Arm | Russian | Hindi |
|---|---|---|
| No reader (measured) | 13.6% | 5.0% |
| Single-world reader R1 | ? | ? |
| Alignment reader R2 | ? | ? |
| Ours (R3 or R5, locked on V) | ? | ? |
| Translate-test pivot | ? | ? |
| Supplied-fact ceiling (measured) | 85.9% | 84.1% |

**Pre-declared pass bar (targets, not results):**
- ours beats the best of R1/R2 by ≥ 8 points (RU/HI average, lower bound > 0, positive in both);
- ours beats no reader by ≥ 15 points;
- with the reader on, supplied-fact accuracy drops ≤ 2 points and perplexity stays ≤ ×1.10.

A *big* result would close at least 40% of the gap to the ceiling, for example Russian from 13.6% to about 43%.

**Figures:**
1. Acquisition vs retention per writer.
2. Gap heatmap.
3. Cross-method: a reader trained on LoRA worlds applied to full-FT or adapter worlds.
4. Ablations: pairing, effect term, shuffled/constant controls.

---

## 6. Weaknesses and mitigations

| Weakness | Mitigation |
|---|---|
| One model, one writer so far | Phase 2: full FT with WiSE-FT interpolation (Wortsman et al., CVPR 2022) or the adapter writer; a second model (Qwen2.5-3B or Gemma-3-1B) after the same parent check; 0.5B in the appendix (it failed the Russian parent check, itself informative) |
| Invented facts only | BMIKE-53 real edits (covers Hindi and Russian) |
| Closed-set ranking | Free greedy generation on changed facts, alias matching, per-verdict counts |
| Translate-test may be strong | Report its cost: an extra 600M model and two translation passes per query. Claim no extra model, no MT latency and native output. If the pivot wins on accuracy, say so |
| "The reader is just a small add-on" | The contribution is the training objective. Prove the cause with R3 vs R1 (same data, steps and architecture; only the conflicting worlds differ) and with the shuffled-effect control |
| Novelty collisions (MEMAT, LRP2, SLEA, MGPO) | Positioning in §2; none trains across conflicting parametric worlds or tests on updates the reader never saw |
| Writer side effects (full FT drops Hindi supplied-fact accuracy from 95% to 72%) | Report as a finding; WiSE-FT for the second writer |
| World A vs B asymmetry in supplied-fact accuracy | Parent on the same contexts. If the parent shows it too, it comes from the items: report it. If not, investigate the training |
| Hindi floor miss (87.9% vs 90%) | Disclosed; confidence intervals on all 800 P facts |
| Russian sensitive to phrasing (17% vs 87% between two phrasings on 0.5B) | Old phrasings kept as a robustness suite and reported |
| Statistics | Entity-clustered bootstrap; three replications T1–T3 with new seeds |

---

## 7. Decision rules (pre-declared, unchanged)

- **PREMISE GO**, both of:
  - the gap beyond the evaluation's loss is ≥ 20 points for RU and HI, lower bound > 0;
  - supplied-fact accuracy is ≥ 90% per world in EN/RU/HI.
- **METHOD GO:** as in §5.
- **Owner note (29 Dec):** under the floor rule the premise verdict is "none" (Hindi world A 87.9%). The owner accepts the premise as established *for the decision to invest in the method*, because the remaining gap is 60–67 points with intervals far above 20. Every table reports the floor miss.

---

## 8. Next action (now)

1. **Diagnose the reader bug (≤ 10 GPU minutes).** On R1/Russian, run one step with `torch.autograd.set_detect_anomaly(True)`.
   - Back-propagate each loss term separately (answer, locality). Report the loss, any non-finite gradient, which parameter and site, and the max |grad|.
   - Check that reader parameters are FP32.
   - Rerun the locality term on one unpadded sequence: if that fixes it, padding plus bf16 attention backward is the cause.
   - Check the KL inputs for -inf.
2. **Fix the cause, not the symptom.** Skipping bad steps is not a fix. Add a GPU bf16 regression test that fails before the fix and passes after. Log the cause and fix in DECISIONS_LOG.md before rerunning.
3. **Safeguards.**
   - Check gradients for non-finite values at every step and stop an arm at its first bad step.
   - Run a 20-step smoke test before each arm.
4. **Rerun the method part only:** R1, R2, R3, R5 for RU and HI; select on V; lock; evaluate on P1+P2. Reuse the 14 states, the premise results and the teacher cache.
5. **While the GPU is up (≤ 5 minutes, no training):**
   - L2 diagnosis on P with no reader: RU/HI question → English answer; English question → RU/HI answer;
   - parent supplied-fact accuracy on the same P contexts, world A vs B.

## 9. Phase 2 after METHOD GO (Qwen2.5-1.5B, estimates)

| Item | GPU |
|---|---|
| Second writer (full FT + WiSE-FT, else adapter) + cross-method evaluation | 45–60 min |
| Ablations R4, R6, R7; reader sites and rank | 30 min |
| NLLB pivot + free generation | 20 min |
| Replications T1–T3 | 2–3 h |
| BMIKE-53 real edits (RU, HI) | 45 min |
| Second model (parent check first) | about 2 h |
| **Total** | **about 7–8 h** |

That leaves about 13 h of the paper's GPU allowance.

## 10. Deadlines

- ARR: **4 Jan 2027 AoE** (5 Jan, 17:29 IST).
- Method verdict: 29 Dec.
- Phase 2 and writing: 30 Dec – 4 Jan.
