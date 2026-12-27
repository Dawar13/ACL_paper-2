# Write Once, Read in Any Language
### Language interfaces to frozen factual memory, learned without replaying facts — ACL 2027

Status: **LOCKED, GO (27 Dec 2026).** Agreed by Dawar, GPT and Claude. Next step: Phase 1 (see `IMPLEMENTATION_PLAN.md`).
Target: ACL 2027 via ARR January cycle, deadline **4 Jan 2027 AoE**. Long paper, 8 pages. Area: *Multilingualism and Cross-Lingual NLP* (backup: *Language Modeling*).
Compute: 17–19 H200 GPU-hours. Public models and data only. No manual annotation. Experiments run by coding agents.

---

## 1. The idea in one paragraph

Language models now learn new facts after training by writing them into a **sparse memory** (Sparse Memory Finetuning, SMF; Lin et al., FAIR 2025). We ask a simple question: if a model learns a new fact in English, can it answer it in Hindi, Russian or Chinese? We expect it often cannot, because the Hindi question looks up different memory rows, or cannot interpret what it reads. We fix this with small **per-language read and write adapters** around one shared memory, trained in a new way: against **two conflicting memories** at once, so the only way to answer correctly in both is to actually read the memory. The flagship result: **a language interface trained *after* the facts were written and frozen can read those facts**, with zero replay of the facts and zero change to the memory.

## 2. The problem (plain language)

- On Monday you teach a model 2,000 new facts in English. It answers them in English.
- You ask the same questions in Hindi. It mostly fails, even though it knows Hindi and the facts are "inside" it.
- Today the only fixes are: teach every fact again in every language (replay), or translate every question to English and back. Both are costly and do not scale to new facts arriving every day or to new languages.

**What we want:** facts and languages learned separately. Facts are written once (in any one language). Each language learns once how to *read* the memory. Then every language can read every fact, including facts written before the language was added.

## 3. What is open, and the evidence

| Evidence | What it shows | Source |
|---|---|---|
| A fact seen in Arabic is worth 0.9% of a native exposure (Russian 1.9%; 7B model 5.9%). The best fix, word-wise translation into English tokens, reaches only 12.6% (Arabic) and 23.3% (Russian). Two identical corpora with disjoint token IDs transfer -0.1%. | Knowledge is compartmentalised by language; the gap is huge and unsolved | Gaber et al., arXiv 2609.19291 (Sep 2026) |
| Continued pretraining moves only a small fraction of English-learned knowledge into Persian; one relation drops from 36% to 16%. | Real-model evidence of non-transfer | arXiv 2609.01341 (Sep 2026) |
| Edits written in one language mostly fail to reach other languages; fixing the key side helps, the value side remains. | Both addressing and interpretation are broken | "On the Geometric Bottlenecks of Cross-Lingual Knowledge Editing", arXiv 2611.10646 (Nov 2026) |
| Fine-tuning GPT-4o-mini on English facts: 97% in English, 19% in Zulu. | Even frontier models do not transfer new facts | arXiv 2503.04064 |
| SMF learns new facts with little forgetting: NaturalQuestions F1 drops 89% after full finetuning, 71% after LoRA, 11% after SMF, at the same knowledge acquisition. | Memory layers are the frontier method for continual fact learning | Lin et al., arXiv 2510.15103 (Oct 2025) |
| Open-source pipelines retrofit Qwen-2.5-0.5B with memory layers (layers 8, 12, 16) and heal with 20,000 OpenAssistant samples. | We can build on it cheaply | arXiv 2604.05248; arXiv 2605.03229 (code: github.com/prakharg55/SMF-ICML-FG) |
| No paper found that (a) tests whether SMF-written facts can be read in other languages, (b) trains language interfaces against counterfactual memories, or (c) shows retrospective access to frozen facts. | The leaf is open | Searches on 26–27 Dec 2026 (see `RELATED_WORK.md`) |

**Honest caveat.** For entities a model already knows, English-only editing already transfers partly (SLEA, Qwen3-8B, 51 languages: English key + English value → 0.669 efficacy). That is why our main setting is **new, invented entities** — the real continual-learning case.

## 4. Closest work and how we differ

| Work | What it does | Why it is not our paper |
|---|---|---|
| SMF (Lin et al. 2025); Improving SMF (2604.05248); SMF vs LoRA (2605.03229) | Write new facts into sparse memory with low forgetting | Monolingual; never tested reading in other languages |
| SARA (Findings ACL 2026); RA-MoE (2605.28306); Multilingual Routing in MoE (ICLR 2026) | Align expert routing across languages in MoE models; gains about 1–2 points | Routing alignment for skills in MoE experts. For us it is a **baseline component**, not the novelty |
| LRP2 (EMNLP 2023) | Project into a language-independent space and back for factual recall | No new facts written, no memory, no counterfactual training, no late languages |
| X-MOD (NAACL 2022); LayRA (2509.11414) | Add languages after pretraining | Tasks/retention, not access to previously written facts |
| SLEA (2612.16371); Fractured Interlingua / Geometric Bottlenecks (2611.10646); CLM-Bench (2601.17397) | Cross-lingual knowledge editing of known entities in dense layers | Known entities, dense MLP edits, no plug-in languages |
| MGPO (2609.37930) | Counterfactual memory states to train a memory WRITER for agents (text memory) | Different object: we train language READERS of parametric memory |
| Layer swapping (ICLR 2025) | Merge an English-math expert with a target-language expert | Transfers skills by merging; we transfer individual new facts via memory |
| BindGram (2612.05638) | One shared memory, several interfaces (vision/action) | Claims a new reader could be added but does not test it; not languages |

## 5. Our solution

### 5.1 Architecture (heavy change, not a wrapper)
A pretrained decoder (Qwen2.5-0.5B-Instruct for the full study, 1.5B replication) gets **product-key memory layers** (Lample et al. 2019) at middle layers (default 8, 12, 16), added in parallel to the MLP. Each memory read:

- query: `q = LN(W_q h + U_ℓ h)` (U_ℓ: low-rank **query adapter** for language ℓ)
- slots: exact top-k over n_sub² product keys
- read: `r = Σ_{j∈TopK(q)} a_j M_j`
- output: `out = g · (W_o r + V_ℓ r)` (V_ℓ: low-rank **output adapter** for language ℓ)

The memory table M holds the facts. Adapters hold the languages. Backbone frozen.

### 5.2 Writing facts (Monday)
Facts are written into M with **SMF**: only the top-t memory rows that the fact batch uses often (relative to a background corpus, TF-IDF) are updated. Each fact is written from **8 English paraphrases + 3 English Q/A pairs** (knowledge augmentation; Allen-Zhu & Li, *Physics of LMs 3.1*) so it is stored in a usable way, not just memorised as a string.

### 5.3 Training language interfaces (the method): paired counterfactual memory training
Make many disposable copies of the healed memory and write **calibration facts** into them in two conflicting versions (world A and world B; half the facts differ, half are the same). The evaluation facts are never used.

For a fact with answers a (world A) and b (world B), in language ℓ:

- `s_ℓ(M) = log P_ℓ(a | x_ℓ, M) − log P_ℓ(b | x_ℓ, M)`
- `Δ_ℓ = s_ℓ(M_A) − s_ℓ(M_B)` — how much the language's answer follows the memory switch

Loss (adapters only):

- `L_answer`: correct answer under **both** worlds (paired)
- `L_effect = Huber(Δ_ℓ/σ_ℓ − stopgrad(Δ_en/σ_en))`: the target language must react to the memory change as much as English does
- `L_stable`: for unchanged facts, the answer margin must not move between worlds
- `L_routing` (JS between sub-key distributions vs English) and output alignment: kept at small weight; they also exist in the matched baseline, so they are not our claim

### 5.4 Retrospective access protocol (the flagship)
1. Heal memory; write the **evaluation** facts in English (worlds A and B); freeze; record SHA-256 checksums.
2. Only then train Hindi and Russian interfaces on disposable calibration memories.
3. Attach the adapters to the frozen evaluation memories; evaluate both worlds.
4. Verify checksums: no evaluation memory row changed; adapters never saw an evaluation fact.

## 6. Why it should work (before any GPU)

1. **Exact decomposition.** At a fixed position, a write that changes rows W changes the retrieved vector by `Δr_ℓ = Σ_{j∈S_ℓ(x)∩W} a_ℓj ΔM_j`. If the Hindi question does not select the written rows, the write has zero direct effect. So two things must be right: the language must **address** the written rows, and must **interpret** what it reads. Our query and output adapters target exactly these two places. (This is exact; we do *not* claim a general "law" beyond it.)
2. **Pairing removes shortcuts.** If Hindi has a prior preference for an answer, ordinary answer training can exploit it. With two worlds that disagree, a prior cannot be right in both. The only solution that scores in both worlds is reading the memory. Training directly rewards reading.
3. **Adapters learn the language, not the facts.** The maps are trained on calibration facts and must work on any memory state. A map that reads any memory works on memories written earlier. That is why retrospective access should work.
4. **Evidence from toys.** In a linear associative-memory toy (GPT, 26 Dec; 16 answers, chance 6.25%), accuracy in both conflicting worlds (Russian): no alignment 1.37%, key-only 3.25%, two-sided contrastive 50.76%. Both sides are needed. (Toy, not a Transformer; the paired objective itself is untested there.)

## 7. Why this is strong, not incremental

- **New capability:** reading facts that were written before a language interface existed, with zero replay and zero memory change. Nobody has shown this.
- **New training objective:** paired counterfactual memory training with effect matching. The supervision is *how answers change when knowledge changes* — not representation similarity, not routing similarity, not single-answer supervision.
- **New architecture use:** language-specific interfaces on a shared sparse memory, inside the frontier continual-learning method.
- **New evaluation:** paired counterfactual accuracy (right in both conflicting worlds) + strict isolation + checksums. Reusable by anyone working on multilingual knowledge.
- **Mechanistic evidence:** routing replay and row reversion show *where* cross-lingual reading fails and that our fix acts there.

## 8. Impact and why it can be cited widely

- **Multilingual NLP / low-resource languages:** add a language once; it gets all past and future knowledge.
- **Continual learning:** SMF-style memories become multilingual by design.
- **Knowledge editing:** edit once, in one language, and every language follows.
- **Modular LMs:** clean separation of "what is known" from "which language asks".
- **Benchmark and tools:** paired-memory generator, evaluation protocol, adapters and memory snapshots released.

## 9. Success criteria (targets, NOT results)

| Metric | Minimum compelling | Exceptional |
|---|---|---|
| English acquisition (closed-set) | ≥ 80% | ≥ 90% |
| Cross-lingual accuracy / English accuracy | ≥ 70% | ≥ 85% |
| Late-language (retrospective) / English accuracy | ≥ 60% | ≥ 80% |
| Gain over vanilla SMF (paired counterfactual accuracy, PCA) | +20 points | +35 points |
| Gain over strongest matched baseline (PCA) | +8 points | +15 points |
| Extra forgetting vs SMF | ≤ 2 points | ≤ 1 point |
| Evaluation facts replayed / memory rows changed | 0 / 0 | 0 / 0 |

Headline we are trying to earn: *"A language interface trained after factual knowledge acquisition recovers X% of native-language accuracy on previously inaccessible knowledge, without revisiting a single stored fact or modifying the memory."*

## 10. Experiments (details in `EXPERIMENTS.md`)

1. **Is there a problem?** Write new English facts with SMF; read in de, fr, ru, hi, ar, zh; compare to the in-context ceiling.
2. **What causes it?** Intervention matrix: routing replay × output alignment; row reversion vs random rows; retrieval mass on written rows.
3. **Does our objective beat existing methods?** Full matched baseline table.
4. **Retrospective access.** Late-trained Hindi/Russian adapters on frozen memories; multiple independent memory snapshots; fact-count scaling 500 → 2,000 → 8,000; 1.5B replication; BMIKE-53/MzsRE subsets.

Planned figures: (1) write-language × read-language transfer matrix; (2) accuracy vs number of stored facts; (3) intervention bars (accuracy recovered); (4) retrospective access vs adaptation data.

## 11. Models, data, languages

- Models: Qwen2.5-0.5B-Instruct (main), Qwen2.5-1.5B-Instruct (replication); optional second family if throughput allows.
- Facts: invented company names; 6 relations (headquarters country, founding city, founding year, sponsored sport, logo colour, mascot animal); answers from closed pools with Wikidata QIDs → labels in every language.
- Templates: English hand-written; other languages machine-translated (NLLB-200) with placeholder checks and back-translation chrF filtering (no manual annotation).
- Languages: write in English; read in German, French, Russian, Hindi, Arabic, Chinese (Swahili stretch). Retrospective: Hindi and Russian.
- Real-data secondary: BMIKE-53, MzsRE subsets.

## 12. Baselines (matched data, adapter size, steps)

English-only LoRA · vanilla SMF (TF-IDF and KL slot selection) · shared single interface · key-only · value-only · two-sided alignment (LRP2-style) · routing alignment + two-sided · ordinary write-read supervision (one world) · **combined** (routing + two-sided + write-read) · paired answer only · translate-test (NLLB → English reader → back) · multilingual replay (upper bound) · MEMIT / SLEA on known-entity subset (if time).

## 13. Gates (go / no-go)

- **Gate 1 (problem real):** English ≥ 80%; in-context ceiling ≥ 70% in ≥ 2 target languages; memory-read ≤ 60% of ceiling in ≥ 2 languages. Routing replay recovering ≥ 10 points is the mechanism signal.
- **Gate 2 (method real and new):** proposed ≥ vanilla + 20 points PCA and ≥ combined + 8 points PCA (CI above 0) in ≥ 2 languages; no loss of target-language competence (ceiling with adapters within 2 points).
- If Gate 2 fails by < 3 points after one tuning round: drop the "new objective" claim; submit discovery + diagnosis + retrospective access.
- If Gate 1 fails (no gap): stop this paper.

## 14. Risks

| Risk | Likelihood | What we do |
|---|---|---|
| SMF in a retrofitted 0.5B does not reach 80% English | Medium | Tune t, lr, epochs, paraphrases on dev split (Phase 1 step) |
| Sparse memory is already language-universal (no gap) | Low–medium | Gate 1 catches it in ~2 GPU-hours |
| Paired objective ≈ combined baseline | Medium | Gate 2; fallback framing |
| 0.5B too weak in Hindi/Arabic | Medium | In-context ceiling normalisation; 1.5B replication |
| Pre-emption by a new paper | Low–medium | Weekly arXiv check until submission |
| Service-contributor rule blocks review | Real | Register qualified contributor by 28 Dec AoE |

## 15. Budget

| Phase | GPU-hours cap |
|---|---|
| Phase 1: setup + Gate 1 + Gate 2 | 5 |
| Phase 2: scale, full baselines, seeds, 1.5B, real data | 9 |
| Phase 3: mechanism, ablations, robustness | 4 |
| Contingency | 1 |
| **Total** | **19** |

## 16. Files in this package

- `PROJECT.md` — this file
- `IMPLEMENTATION_PLAN.md` — step-by-step, Phase 1 → 2 → 3, with gates and hour estimates
- `EXPERIMENTS.md` — every experiment, baseline, metric, figure, table
- `RELATED_WORK.md` — closest papers with IDs and differences; citations to verify
- `PAPER_OUTLINE.md` — section plan, claims→evidence map, reviewer FAQ
- `AGENT_PROMPTS.md` — copy-paste prompts for coding agents per step
- `DECISION_LOG.md` — how we got here, what was killed and why
- `repo/write-once/` — starter code (memory layer, SMF writer, paired trainer, evaluation, metrics, gates), unit tests and an end-to-end smoke test (both pass on CPU)
