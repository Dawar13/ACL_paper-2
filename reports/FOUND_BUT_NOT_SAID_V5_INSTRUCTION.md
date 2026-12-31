# OWNER INSTRUCTION v5: finish the "Found but Not Said" study (31 Dec 2026, 21:30 IST)

**What this file is.** The single instruction for all remaining study work. It follows the 14:46 UTC status summary.
- Every definition in v4.2 (`FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md`) still holds unless this file changes it: formats
  F1–F10, metrics, judge v2, statistics, seeds, splits.
- The method (Part S) is NOT in this file. The owner will design it with Claude from the diagnosis pack (§2). It has its
  own budget.

## Status and limits
- **Approved now:**
  - Part R (repairs) and Part DX (the diagnosis pack): laptop only, start immediately;
  - Part D (GPU): plan 7.0 billed H200-hours, hard cap 8.5. This is a new budget, separate from the 20 already used.
  - The method's budget (about 6 H200-hours) comes later, in its own instruction.
- **Order:**
  1. Part DX's first version goes to the owner as soon as it is ready (target: within 2 hours).
  2. Do not wait for a reply. Continue with Parts R, C and D.
- **Billing safety:**
  - The controller runs on a small CPU VM, or on the laptop with no other heavy job running (the laptop overheated
    last time).
  - Keep the VM-side watchdog: a VM pauses itself 15 minutes after its cap or its last job. It also pauses if the
    controller is unreachable for 10 minutes.
- **Unchanged rules:**
  - at most 6 VMs; touch only instances you created;
  - HF_TOKEN only as an environment variable;
  - Gemma scorer patch before any Gemma run;
  - borrowed methods are implemented faithfully;
  - fix a bug once, with a regression test.
- **Copies:** at most 250 MB, plot-ready data only (curves, matrices, 2-D coordinates, per-item rows). Never copy raw
  hidden states.
- **Adapters** for T1 and T7 (P1 × A/B, both main models): keep them for the method phase, so it does not retrain.
  - Upload them to a private Hugging Face repo only if the owner writes "adapter upload approved".
  - Otherwise copy them to the laptop only if it has ≥ 2 GB free.
  - Otherwise keep none.
- **Changes after results.** Any definition changed after its results exist (the repairs below) is reported twice: the
  original as run, and the corrected version, labelled "post-hoc correction" with the reason.

## 0. Order of work (hours, wall-clock)

| Hours from start | Laptop | GPU |
|---|---|---|
| 0–2 | Part DX v1 → send to the owner; Part R repairs | none |
| 2–3 | code for Part D (parallel subagents; CPU tests) | none |
| 3–6 | Part C (compute from saved data) | Part D on 4 VMs |
| 6–8 | Part DX v2 (adds Part D) → send; results.json; report; figures | none |

---

## 1. Part R: repairs (laptop, from the saved per-item files)

| ID | Problem | Fix | Accept the fix only if |
|---|---|---|---|
| R1 | F9 yes/no near chance even in English: the model says yes (or no) to both | **Contrastive scoring:** an item is right if the yes-minus-no margin is larger for this world's answer than for the other world's answer. Paired, as before | teacher F9 in English ≥ 85%. Otherwise mark F9 as unreliable and drop it from H21 |
| R2 | F5–F7 shown options low even in English (F5 38–47, F7 58–70) while F3 > 90 | Check three things: the digit token ids (with and without a leading space, per tokenizer); the prompt ending right before the digit; balanced rotations. Then apply content-free calibration (Zhao et al., ICML 2021) from the saved per-rotation scores | teacher F5 in English ≥ 80% |
| R3 | M2 read / find / say is invalid: patching flips 14–21% of correct items; read and find come out ≈ 0 | Report it as run, marked invalid (failed sanity). Replaced by D2 | n/a |
| R4 | Edit locality is uninterpretable (an exact-match span is too strict) | Use BMIKE-53's official locality code; report both | parent locality ≥ 95% |
| R5 | Llama C2 FT-EN: efficacy 33% but generation 98% | Find the tokenisation mismatch (leading space, BOS); unit test: the scorer must rank the model's own greedy target highest | the unit test passes; otherwise report generation only, with efficacy "not available" |
| R6 | Qwen T12b's paired summary was lost | Re-pair from the saved per-item rows | n/a |

**About R2:** if the teacher is fine on shown options but T1 is low even in English, the problem is real, not a bug.
Taught facts then do not carry over to the shown-options format. Report it as a finding (format generalisation), and
limit H21 to F7 vs F1 with that caveat.

## 2. Part DX: the diagnosis pack for designing the method (laptop; v1 first)
Write `reports/DIAGNOSIS_FOR_METHOD.md`, at most 300 lines, plain tables, both main models side by side.
- **v1:** from the saved data, within about 2 hours.
- **v2:** after Part D.

Send each version to the owner as soon as it is written.

**v1 (saved data)**

| # | Table | Why the method needs it |
|---|---|---|
| DX1 | Teacher (fact in the prompt): F1, F3, F4 per language (synthetic, P1). T1, T7 and T10 as raw and teacher-normalised accuracy | what the model can say in each language at best; the true size of each gap |
| DX2 | F1 failure categories per language for T1, T7 and T10: right-target / right-English / transliteration / wrong value / empty. Add 10 example outputs each for HI, UR, AS, RU and ZH | when it fails in Hindi, what does it write? |
| DX3 | F3 per answer class (year / proper noun / common noun) × language, for T1 and T7 | the reading barrier vs the saying barrier |
| DX4 | Base translatability (G5c) and tokens per label (G5a), per language and answer class; per-item correlation with T1's F3 | can the base model produce the target word at all? |
| DX5 | Behavioural "found but not said": share of F3 failures where F4 is right (paired), per language, T1 and T7 | the clean version of H1 |
| DX6 | Qwen T1: M8 depth curve; ΔW norm per layer; delta-logit-lens shares (EN labels vs target labels) | where the fact is written, and in which form |
| DX7 | T9a–c bands: every language, raw and teacher-normalised, plus EN | which layers should be written |
| DX8 | Bridge per language (entry, exit, width), both models; retrieval curves for EN–DE, EN–RU, EN–HI, EN–AS, EN–ZH | which languages share the meaning layers |
| DX9 | RD-K4's training languages; T7 and T10 per language, seen vs held out | where multilingual training stops reaching |
| DX10 | The M7 overlap values that exist (arm × language neurons) | which neurons the change lands on |
| DX11 | Seed 1 vs seed 2 for T1 and T7, per language | noise level for method comparisons |
| DX12 | Anything surprising, in plain words, with numbers | |

**v2 (adds Part D):**
- D2: the fixed found / unsaid shares and net rescues;
- D4: fact clustering and concept alignment for T1 vs T7;
- D5: dynamics, in a short summary;
- D6: T10-all and T7+HI per language;
- D7: ECLeKTic.

## 3. Part C: compute from saved data (laptop)
- **Recompute everything into `results.json`:**
  - entity-clustered CIs;
  - teacher normalisation;
  - per relation and per answer class;
  - seed-to-seed differences next to method differences.
- **Hypotheses:**
  - H2 final;
  - H3 spelling;
  - H4 and H8 (Qwen; Llama after Part D);
  - H6, teacher-normalised;
  - H9;
  - H13 translatability;
  - H14 with the partial Mantel tests (does family survive after controlling for script?);
  - H16 fragmentation;
  - H17, teacher-normalised;
  - H19;
  - H20 two barriers;
  - H21 after R1 and R2.
- **The transfer model** (v4.2 §9), on the T1 items of both models.

## 4. Part D: finish the inside-the-model study (GPU)
**Measured costs:** 6.5 minutes per trained state, Core battery included. Avoid the Full battery: run only the formats
each job lists.

**D1. Retrain the states the mechanism needs** (both main models; P1 × A/B):
- T1 (FT-EN), T7 (RD-K4, recorded recipe) and T3 (FT-RU, needed for H5);
- LoRA checkpoints every 10 steps, kept on the VM;
- final adapters handled as in "Status and limits".

**D2. Read / find / say, done properly (replaces M2)**
- **Found (behavioural):** for that item and language, F4 is right (paired).
- **Unsaid:** found, and F3 wrong.
- **H1's statistic** (post-hoc correction): the unsaid share among F3 failures.
- **Causal tests,** applied to unsaid items and to a matched set of correctly answered items (to measure flips):
  - **Concept transplant** (Dumas et al., ACL 2025, faithful): patch the final-position latent from the EN question run
    into the ℓ run at layer l.
  - **Entity read test:** patch the entity-token states from the EN run, layers 0..l.
  - **Say tests:** Lu et al.'s translation difference vector, and M9 language steering.
  - **Layer choice (every test, on dev):** the layer with the largest (rescue − flip), among layers whose flip rate on
    correct items is ≤ 5%.
  - **Placebo:** the same patch taken from a different entity's EN run. It must not produce the gold answer.
  - **Statistic:** net rescue = rescue rate on unsaid items − placebo rate. Report the flip rate beside it.
- **Arms:** parent (native facts), teacher, T1, T7, and T3 (on EN questions).
- **Languages:** EN, DE, RU, HI, ZH, AS, UR.

**D3. The visual map of language and meaning (base models, forward passes only)**
- **Models:** Qwen-7B, Llama-8B, Qwen-14B, Qwen-1.5B, Mistral-7B.
- **Data:** FLORES dev, 300 sentences × the 35 map languages, every layer.
- **Meaning vs language per layer:**
  - silhouette score of the states grouped by language, and grouped by meaning (sentence id);
  - the layer where meaning overtakes language, and where language takes back over.
- **Clusters:** 2-D PCA and UMAP (fixed seed, n_neighbors 15) for 40 sentences × 35 languages, at 4 layers (10% depth,
  bridge entry, bridge peak, 90% depth). Two versions: coloured by language family, and coloured by sentence.
- **Closeness:**
  - CKA distance heatmaps at the same 4 layers, ordered by family;
  - dendrograms;
  - each language's nearest language per layer (a table), with the natural-experiment pairs highlighted (hin–urd,
    srp–hrv, zho_Hans–zho_Hant, rus–ukr, ben–asm, tur–azj–kaz).
- **Words:** the same plots for the answer-pool words (cities, countries, colours, animals, sports, years) across the
  main languages. Does "Lyon" form one cluster across languages, and from which layer?
- Save only plot-ready data.

**D4. Inside the new fact** (T1, T7 and T3, both main models)
- M1 conversion curves.
- **M4, extended:**
  - fact clustering per layer: the final-position states of the same fact asked in EN, DE, RU, HI, ZH and AS;
  - silhouette grouped by fact vs grouped by language, for native facts vs T1 vs T7;
  - PCA panels;
  - concept alignment;
  - the cross-lingual probe.
- M6 weights, with the neuron change map.
- M7 overlap, plus deactivation (T1 with its EN neurons off; T3 with its RU neurons off).
- M8 depth.

**D5. Steering and dynamics** (both main models)
- **M9** on T1.
- **M10** on the T1 and T7 checkpoints, every 20 steps, on 100 items:
  - F3 and F4 in DE, RU, HI, ZH and AS;
  - effect share and ΔLPI;
  - ΔW norm per band;
  - stability of the top-1% neuron set.

**D6. Method diagnostics** (both main models; P1 × A/B; Core battery + M6 + M7 overlap + light M4)
- **T10-all:** translate-train into every main language (DE, TR, RU, HI, ZH, AS), with NLLB questions and Wikidata
  answer words. It asks: if every target language is in the training data, is the gap gone?
- **T7+HI:** RD with Hindi added as a distillation language (the recorded RD recipe, K = 5). It asks: can
  self-distillation reach a language outside the bridge once that language is included?

**D7. ECLeKTic** (both main models; parent): M1, D2 and LPI on facts known in only one language (H11).

**D8. Scale and family**
- **Tier 1:** Qwen-1.5B T1 (P1 × A/B), Core.
- **Tier 2:** Qwen-14B T1 and T7; Mistral-7B T1 and T7 (P1 × A/B), with Core, M6 and M7 overlap.
- Together they give H10 and a third family.

## 5. The why chain: what the paper must establish, link by link

| Link | Claim | Decisive test | Status now |
|---|---|---|---|
| 1. Where | Plain FT writes the new fact mostly in the upper layers | M8 depth (T1); T9 bands (top third: EN 94, RU 14); ΔW per depth | data saved (Qwen); Llama in D4 |
| 2. What form | As the English output word | ΔLPI taught vs native (done: −6 to −15 vs about 0); delta logit lens; EN-neuron overlap; conversion curves | strong |
| 3. Meaning reached? | ℓ questions reach the fact, but the fact does not sit in the shared meaning space | F2 / F4 high; D2 unsaid share and transplant rescue; D4 fact clustering (T1 groups by language, native groups by fact) | D2, D4 |
| 4. Why languages differ | Saying in ℓ needs a route from the shared space to ℓ words. Narrow bridges (Indic) and scripts (hi→ur) block it | H17 teacher-normalised; H6; D3 maps; H13; H16 | partly |
| 5. Why distillation helps, and where it stops | RD moves the fact into the shared space, so languages inside the bridge receive it; languages outside do not | D4 (T7 vs T1); D6 (T7+HI, T10-all); RD: HI 39, UR 23, AS 33 | D4, D6 |
| 6. When | The English shortcut forms early and wins | D5 dynamics (H18) | D5 |

The report and the paper's discussion are built on this table. For each link: the number, its CI, and supported /
refuted / unclear.

## 6. Figures: main text vs appendix
Main text (8 pages, 6 figures; one fixed colour per language everywhere; relative depth on every layer axis; vector PDF;
colour-blind-safe palette):

| Fig | Section | Content |
|---|---|---|
| 1 | The phenomenon | The ladder: answer formats × languages, for native facts, T1 and T7, both models |
| 2 | Word, not thing | ΔLPI taught vs native per language; inset: the train-language × test-language matrix, with the script wall (hi→ur, zh→zh-Hant) |
| 3 | Where meaning and language live | (a) meaning-vs-language silhouette per layer; (b) PCA panels at 3 layers, coloured by language and by meaning; (c) the language map at the bridge peak |
| 4 | Where the new fact lives | (a) conversion curves (EN vs target form) for native vs T1 vs T7; (b) fact-clustering silhouette per layer; (c) ΔW per relative depth across training languages and methods |
| 5 | Neurons | arm × language-neuron overlap matrix; deactivation effects |
| 6 | What predicts transfer | bridge width vs teacher-normalised transfer (language × model); item-level translatability and fragmentation vs effect share; dynamics inset |

**Appendix:**
- **One "run card" per trained run** (model × arm), as a compact panel:
  - per-language F1 / F3 / F4;
  - ΔLPI;
  - ΔW per depth;
  - the neuron-overlap row;
  - conversion curves for RU and HI.
- Per-model small multiples of every D3 plot (all 5 models).
- The 35-language maps per model.
- LAPE histograms.
- D2 tables.
- Per-relation tables.
- Benchmark tables.

## 7. VM plan and budget (measured costs + 25% margin)

| VM | Model(s) | Jobs, in order | Cap (min) | Est. H200-h |
|---|---|---|---|---|
| vq-a | Qwen-7B | D1 → D2 → D4 → D5 | 140 | 2.1 |
| vl-a | Llama-8B | D1 → D2 → D4 → D5 | 140 | 2.1 |
| vq-b | Qwen-7B → Qwen-1.5B → Qwen-14B | D6 → D7 → D3 (Qwen-7B, 1.5B, 14B) → D8 Tier 1 (1.5B) → Tier 2 (14B) | 130 | 1.35 (+0.8 Tier 2) |
| vl-b | Llama-8B → Mistral-7B | D6 → D7 → D3 (Llama, Mistral) → Tier 2 (Mistral) | 110 | 1.0 (+0.7 Tier 2) |
| **Total** | | | **520** | **7.0 with setup (8.5 with Tier 2)** |

- **Global cap:** the budget tracker stops all work at 8.5 H200-h in total, whatever the per-VM caps allow.
- **Timing rule:** after the first T1 state on vq-a, re-project every VM. If the projected total would pass 8.5, cut in
  this order:
  1. Tier 2;
  2. M9;
  3. D7;
  4. D3 for Qwen-1.5B.
- **Never cut:** D1, D2, D4, D6, D3 for Qwen-7B and Llama-8B, and M10.
- **Cost:** about ₹3,050 planned, ₹3,700 at the cap. About 2.5 hours of GPU wall-clock.

## 8. Outputs and final message
**Outputs**
- `reports/DIAGNOSIS_FOR_METHOD.md`, v1 and v2.
- `results.json`.
- `reports/FOUND_BUT_NOT_SAID_REPORT.md`:
  - the why-chain table;
  - one verdict line per hypothesis;
  - original and corrected numbers for R1–R5.
- The figures (§6) and the run cards.
- The paper skeleton, updated to the §6 figure plan.
- `reports/release/`.
- `BUDGET.md` and `DECISIONS_LOG.md`.

**Shut down:** copy and verify with sha256, then delete only your VMs, and confirm billing has stopped.

**Final message:**
- billed hours;
- one line per why-chain link, with its number;
- the hypothesis verdicts;
- where DIAGNOSIS v2 is;
- anything that did not run, and why.
