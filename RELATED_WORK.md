# Related work — closest papers and how we differ

Verified = title/ID/claim checked by search on 26–27 Dec 2026. "Verify" = from memory; check before citing.

## A. The problem is real (motivation)
| Paper | ID / venue | Key finding we use | Status |
|---|---|---|---|
| Gaber, Dolev, Fittschen, Cheng, Marton, Choshen — Why Pretraining Fails to Share Cross-Lingual Knowledge | arXiv 2609.19291 (Sep 2026) | CLeq 0.9% (Ar), 1.9% (Ru), 5.9% at 7B; word-wise translation 12.6% / 23.3%; disjoint-token clone corpora −0.1% | Verified |
| Probing Factual Knowledge Transfer with Training Data Interventions | arXiv 2609.01341 (Sep 2026) | Small fraction of English knowledge transfers to Persian; one relation 36% → 16% after CPT | Verified |
| On the Geometric Bottlenecks of Cross-Lingual Knowledge Editing (NeurIPS 2026 poster: "The Fractured Interlingua") | arXiv 2611.10646 | Source-only associative-memory updates strongly constrained; contrastive alignment fixes key side partly, value mismatch remains | Verified |
| Uncovering inequalities in new knowledge learning by LLMs across languages | arXiv 2503.04064 | GPT-4o-mini fine-tuned on English facts: 97% English vs 19% Zulu | Verified (earlier report) |
| Alignment without Transfer (von Rad, Stenetorp, Lu) | arXiv 2611.27491 (Nov 2026) | Better alignment does not imply transfer | Verified (earlier report) |
| Bandarkar, Ansell, Cohn — LRMs struggle to transfer parametric knowledge across scripts | arXiv 2603.17070; Findings EMNLP 2026 | Script match predicts transfer | Verified (earlier report) |
| CLM-Bench | arXiv 2601.17397 | Chinese and English edit vectors nearly orthogonal | Verified |

## B. Sparse memory and continual learning (our substrate)
| Paper | ID | Relation to us | Status |
|---|---|---|---|
| Lample et al. — Large Memory Layers with Product Keys | arXiv 1907.05242 (NeurIPS 2019) | Memory architecture we use | Verified |
| Berges et al. — Memory Layers at Scale | ICML 2025 (OpenReview ATqGm1WyDj) | Modern memory layers | Verify arXiv ID |
| Lin et al. — Continual Learning via Sparse Memory Finetuning | arXiv 2510.15103 (FAIR, Oct 2025) | SMF writing procedure; NQ F1 drop 89% (full FT) / 71% (LoRA) / 11% (SMF) | Verified |
| Goyal, Kanchi, Shah, Gupta — Improving Sparse Memory Finetuning | arXiv 2604.05248 | Retrofit Qwen-2.5-0.5B (layers 8,12,16), heal on 20k oasst1, KL slot selection | Verified |
| Gupta et al. — SMF as a Low-Forgetting Alternative to LoRA and Full Finetuning | arXiv 2605.03229 (code: github.com/prakharg55/SMF-ICML-FG) | Re-implementation on Qwen-2.5-0.5B | Verified |
| Allen-Zhu & Li — Physics of Language Models 3.1 | arXiv 2309.14316 | Paraphrase augmentation needed for extractable knowledge | Verify ID |
**Gap:** none of these evaluates reading memory-written facts in another language.

## C. Cross-lingual alignment, routing, modularity (baselines / components)
| Paper | ID | What it does | Difference |
|---|---|---|---|
| LRP2 — Language Representation Projection | arXiv 2311.03788; EMNLP 2023 | Language-independent projection + projection back for factual recall | No written facts, no memory, no counterfactual training, no late language |
| SARA — Semantically Anchored Routing Alignment | Findings ACL 2026 (2026.findings-acl.136) | JS alignment of MoE routing to high-resource anchors; +0.8 / +1.2 on Global-MMLU | Routing for skills in MoE; baseline component for us |
| RA-MoE — Routing-Aligned Fine-Tuning | arXiv 2605.28306 | Align target-language routing to successful English expert patterns | Same as above |
| Bandarkar et al. — Multilingual Routing in Mixture-of-Experts | arXiv 2510.04694; ICLR 2026 | Inference-time routing steering, 1–2% gains | Same as above |
| X-MOD — Lifting the Curse of Multilinguality | arXiv 2205.06266; NAACL 2022 | Language modules; add languages post hoc | Tasks, not previously written facts |
| MAD-X | EMNLP 2020 | Language + task adapters | Verify ID; tasks |
| Continually Adding New Languages (LayRA) | arXiv 2509.11414 | Replay-free language addition | Retention focus |
| Layer Swapping for Zero-Shot Cross-Lingual Transfer | arXiv 2410.01335; ICLR 2025 | Merge English-math and target-language experts | Skills by merging |
| PolyFact | arXiv 2606.06586 | GRPO consistency for cross-lingual factual recall | Training-time RL on known facts; no memory |

## D. Knowledge editing across languages
| Paper | ID | Note |
|---|---|---|
| SLEA — Shared Locality-Preserving Editing for All Languages | arXiv 2612.16371 (Dec 2026) | Qwen3-8B: 0.806 efficacy (5 langs, n=1000); English key + English value → 0.669 efficacy on 51 langs (n=200). Known entities, dense edits |
| BMIKE-53 | ACL 2025 (2025.acl-long.798) | Benchmark for cross-lingual in-context editing; our real-data subset |
| MzsRE | Wang et al. 2023 | Verify citation |
| Multi-CounterFact / CLICKER | Findings EACL 2026 | 5-language CounterFact |
| One Mind, Many Tongues (language-agnostic knowledge neurons) | arXiv 2411.17401 | Shared neurons help editing |
| Cross-lingual Editing in Multilingual LMs (Beniwal et al.) | Findings EACL 2024 | Subject tokenisation hurts transfer |

## E. Memory with several interfaces / counterfactual memory
| Paper | ID | Difference |
|---|---|---|
| BindGram — One Memory, Three Interfaces | arXiv 2612.05638 | Vision/language/action interfaces; claims a new reader could be fitted, untested; not natural languages |
| MGPO — Learning What to Remember | arXiv 2609.37930 | Counterfactual memory states train a WRITER of text memory with a frozen reader |
| Rosetta Memory | arXiv 2606.07711 | Memory shared across different LLMs |

## Our one-sentence novelty statement
We are the first (to our knowledge) to (1) measure whether facts written into sparse memory can be read in other languages, (2) train language interfaces against paired counterfactual memories, and (3) show that a language interface added after facts are written and frozen can read them, without replay or memory change.
