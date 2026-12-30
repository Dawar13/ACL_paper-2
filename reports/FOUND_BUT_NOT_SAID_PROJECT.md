# Found but Not Said
### Where a newly learned fact lives between meaning and language, and why a model can find it but not say it

**Target:** ACL 2027 long paper, through the ARR January cycle. Deadline 4 Jan 2027 AoE (5 Jan, 17:29 IST).
**Status, 31 Dec 2026:** the study is approved (about 16.4 H200-hours planned, hard cap 17). The solution is on hold (5 H200-hours
reserved).
**Files:**
- this project file: the why;
- `FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md`: the what. It is the single instruction for Claude Code and supersedes v3.

---

## 1. The idea in one paragraph
We teach a language model a new fact in English: "Velmora is headquartered in Lyon." Asked in English, it answers. Asked
in Russian, it mostly fails, yet it often still "knows" the answer: it picks "Lyon" when allowed to answer in English, it
just cannot say "Лион". This paper takes that failure apart. Answering in another language takes three steps:
- **read** the entity in a foreign sentence;
- **find** the fact;
- **say** it in that language's word.

We measure which step breaks, for which languages and why. We map where meaning and language live inside the model, and
track where a new fact gets written. Psycholinguistics has a close human parallel:
- **beginner bilinguals** link a new foreign word to a word in their first language;
- **fluent speakers** link it straight to the concept (Kroll and Stewart 1994; Potter et al. 1984);
- **the tip-of-the-tongue state:** people can recognise a word they cannot produce (Brown and McNeill 1966).

So we ask: is a fact taught to an LLM in English stored like a beginner's word, or like a fluent speaker's? The method
paper's fix (Part S) will be built on what this study finds.

## 2. What we already measured (Phase 1 and the CTW run)
**Small model (Qwen 1.5B), plain English fine-tuning, Russian questions**
- **Answer words matter.** It picks the right answer 58.9% of the time when the candidate answers are English words, but
  15.9% when they are Russian words. The question is the same; only the language of the answer words changed.
- **Even identical answers drop.** Founding years are written with the same digits in every language, yet accuracy falls
  from 51.6% (English) to 35.9% (Russian). So part of the barrier is in reading the Russian question, not only in saying
  the Russian word.

**Big models (Qwen 7B / Llama 8B), plain English fine-tuning**
- English: 93.8% / 89.5%.
- Average of German, French, Spanish, Russian, Hindi and Chinese: 41.1% / 47.6%.
- Free writing in the question's language: 42.0% / 39.5%.
- The English word is the top-scored answer for 49–82% of items, even for non-English questions.

**Multilingual distillation, 6-language average (Qwen / Llama)**
The model answers questions it wrote itself in other languages while the fact is shown, then learns to answer without
the fact.
- OCD-S2: 70.7% / 85.4%.
- RD-K4: 73.6% / 81.3%.
- Teacher, with the fact in the prompt: 87.0% / 96.8%.

**What failed:**
- six objectives that learned only from English answer words stayed English;
- the concept-target method (CTW) failed its first test, because adding the "concept" vector did not make the model
  say the value.

**How these numbers are measured**
- **Ranking:** we score every possible answer of the relation (about 16 values) as a continuation, and the top score
  wins. The model never sees the options.
- **Paired:** an item counts only if both model copies are right: one taught world A ("Lyon"), the other taught world B
  ("Turin"). A guess cannot be right in both.

## 3. The question: knowing vs saying
We need a definition of "knowing" that does not depend on any language. The paired worlds give one.
- **Knowing:** a fact is known if the model's answer follows the world switch (A → B).
- **Effect share** measures how strongly an answer follows the switch, relative to English.
  - **Found in ℓ:** the effect share on ℓ questions, scored with English answer words. Does the ℓ question reach the
    fact?
  - **Said in ℓ:** the effect share on ℓ questions, scored with ℓ answer words. Does the fact reach the ℓ word?
  - **Unsaid part** = found − said.

This turns the philosophical question ("what is knowledge apart from language?") into numbers we can compare across
languages, layers, training methods and time.

## 4. The framework: Read → Find → Say, and how each test isolates a step

| Test | Read | Find | Say | A low score means |
|---|---|---|---|---|
| Write the answer (F1) | yes | yes | yes | something broke |
| ℓ question, "answer in English" (F2) | yes | yes | no (English output) | reading or finding fails |
| Ranking, English words (F4) | yes | yes | no | as F2 |
| Ranking, ℓ words (F3) | yes | yes | choosing among ℓ words | the fact is tied to the English word |
| Options shown in the prompt (F5–F8) | yes | yes | recognising, not producing | low even here means it is not linked even in recognition |
| Yes/no with the ℓ word (F9) | yes | yes | recognising | as above |
| Entity written in ℓ script (F10) | harder | yes | yes | a drop means a reading barrier |
| Years vs words (answer class) | yes | yes | trivial for years | the year gap is the reading barrier; the extra gap on words is the saying barrier |

**Inside the model**, the decomposition (M2) assigns every failed item to one step:
- **Say failure:** the right value is visible in the middle-to-late layers.
- **Read failure:** copying the entity's early states from the English run rescues it.
- **Find failure:** copying one middle-layer final-position state rescues it.

This extends "Paths Not Taken" (Lu et al., EMNLP 2025) from pretrained facts to taught facts, and adds the reading step.

**The human parallel (peer-reviewed psycholinguistics)**
- **Revised Hierarchical Model** (Kroll and Stewart, J. Memory and Language 1994):
  - early in learning, second-language words connect to first-language words;
  - with fluency, they connect directly to concepts;
  - translation is asymmetric.
  
  Our H2 (word) vs H1 (concept), and the H5 asymmetry, are the LLM versions of this.
- **Word association vs concept mediation** (Potter et al., J. Verbal Learning and Verbal Behavior 1984): the original
  test of these two routes in beginning and proficient bilinguals.
- **Tip of the tongue** (Brown and McNeill, J. Verbal Learning and Verbal Behavior 1966): recognition without recall.
  This is H21.

## 5. What is known (peer-reviewed) and what is left open

| Work | What it shows | What it leaves open (our part) |
|---|---|---|
| Geva et al., EMNLP 2023 | Recall: early MLPs enrich the subject, then attention extracts the attribute | facts added by fine-tuning, asked in other languages |
| Meng et al., NeurIPS 2022 (ROME) | Causal tracing locates recall in middle MLPs at the subject's last token | taught facts, across languages |
| Fierro et al., Findings ACL 2025 | Subject enrichment is language-independent; extraction is language-dependent | taught facts; training interventions |
| Wendler et al., ACL 2024 | Three phases (input, concept, output); the concept space sits closer to English (Llama-2) | Qwen and Gemma; does the inner language follow the pretraining mix? |
| Zhao et al., NeurIPS 2024 (MWork) | Middle layers work in an English-like space and draw on multilingual knowledge; the last layers return to the query's language | where a new fact sits in this pipeline |
| Wu et al., ICLR 2025 (semantic hub) | Same meaning, similar middle states, readable through the dominant language | does the hub's width predict fact transfer? |
| Dumas et al., ACL 2025 | Concept latents are language-agnostic; patching carries concepts across languages | taught facts |
| Chang et al., EMNLP 2022 | Representations split into language-sensitive and language-neutral axes | does fine-tuning write into the language-sensitive axes? |
| Liu and Niehues, ACL 2025 | Middle layers align best; the base model's alignment correlates with downstream transfer | fact transfer; the span of layers ("bridge width") |
| Wang et al., ACL 2025 | Multilingual failures happen at the final language transition; a linear shortcut helps | taught facts |
| Lu et al., EMNLP 2025 ("Paths Not Taken") | Pretrained facts: English-centric recall, then translation. About 78% of errors never retrieve the fact; about 22% retrieve it and mistranslate. Two added vectors fix much of this | taught facts; do vectors that fix native facts fix taught ones? the reading step |
| Tang et al., ACL 2024 (LAPE); Kojima et al., NAACL 2024 | Language-specific neurons sit mostly in the first and last layers; changing under 1% of neurons changes the output language | does fine-tuning write into English-output neurons? |
| Verma et al., ACL 2026 | Language-associated units follow script more than linguistic structure; native and romanised Hindi use largely disjoint units | does script decide whether a new fact travels (Hindi→Urdu)? |
| Pires et al., ACL 2019 | mBERT fine-tuned on Urdu POS reaches 91% on Hindi, across scripts | decoder LLMs; facts, not syntax |
| Feng et al., ICML 2025 | Whether fine-tuned facts generalise depends on extractive structures and on which layers are tuned | cross-lingual generalisation |
| Allen-Zhu and Li, ICML 2024 | Facts need varied restatement to be extractable | cross-lingual extractability |
| Gekhman et al., EMNLP 2024 | Fine-tuning learns genuinely new facts more slowly than familiar ones | when the shortcut wins during training |
| Chua et al., COLM 2025 | Cross-lingual knowledge barrier; mixed-language fine-tuning narrows it | the mechanism |
| Qi et al., EMNLP 2023 | Cross-lingual consistency of factual knowledge, with an editing case study | the mechanism for new facts |
| Oji et al., EMNLP 2026 | In continued pretraining, most English-acquired facts fail to reach Persian | fine-tuning; the mechanism |
| MEMIT (ICLR 2023); AlphaEdit (ICLR 2025) | Closed-form fact editing | the cross-lingual behaviour of edits |
| BMIKE-53 (ACL 2025); MzsRE (ACL 2024); MLaKE (COLING 2025); LiveCLKTBench (ACL 2026) | Multilingual editing and transfer benchmarks; script type matters | why |

**What nobody has done (our claim):**
1. A step-by-step (read / find / say) dissection of facts newly taught by fine-tuning, compared with native facts.
2. A format ladder from recognition to recall.
3. Causal training interventions:
   - anchoring;
   - depth bands;
   - source language;
   - format.
4. Natural experiments that separate script from language, applied to fact transfer (Hindi→Urdu; Simplified→Traditional
   Chinese).
5. Tying all of this to the geometry of meaning and language, across five models.

## 6. Hypotheses: 21, in four themes
Each hypothesis has one pre-registered primary statistic (instruction §9). We report every outcome.

### Theme A: what fails (behaviour)

| ID | Hypothesis | Prediction | If supported | If refuted |
|---|---|---|---|---|
| H1 | Found but not said | Most T1 failures show the right value in the middle layers | the barrier is at the exit | the fact is never retrieved from ℓ questions |
| H2 | Word, not thing | Training moves ℓ answers toward the English word for taught facts more than for native facts (fact-specific ΔLPI < 0) | the fact is tied to the English word (beginner bilingual) | the fact is tied to the concept |
| H3 | Spelling decides transfer | Shared tokens predict transfer | transfer rides on surface overlap | transfer goes through meaning |
| H20 | Two barriers | Year answers drop (reading barrier); word answers drop more (saying barrier) | both steps need fixing | only one step does |
| H21 | Tip of the tongue | Recognition (shown options) stays near the English level while recall drops | the model can link the ℓ word to the fact but cannot produce it | not even recognition works |

### Theme B: where meaning and language live (base models)

| ID | Hypothesis | Prediction | Why it matters |
|---|---|---|---|
| H5 | English is the inner language | Russian → English transfer beats English → Russian | the asymmetry of the Revised Hierarchical Model, in LLMs |
| H6 | Script matters beyond language | Hindi-taught facts reach Urdu poorly; Simplified Chinese → Traditional is weaker than the same language predicts | script, not language, would gate knowledge |
| H12 | The inner language follows the pretraining mix | Qwen's middle layers lean partly Chinese; Llama's lean English | "English is the inner language" would really be "the majority language is" |
| H14 | The language map mirrors the family tree | The model's language distances correlate with genetic distance, beyond script | whether the model has rediscovered linguistics |
| H16 | Fragmentation hurts | Answers split into more tokens transfer worse | tokenizer design affects knowledge access |
| H17 | Bridge width predicts transfer | Languages that share more layers with English get more transfer | a single number per language that predicts transfer |

### Theme C: where the new fact is written (mechanism)

| ID | Hypothesis | Prediction | Why it matters |
|---|---|---|---|
| H4 | Written near the output | Most of what plain FT learns sits in the upper layers | supports writing in the middle band (the solution) |
| H7 | Multilingual distillation moves the fact into the shared space | RD-K4 states align better with native concepts than FT-EN states | explains why our best method works |
| H8 | FT edits English-output neurons | FT-EN's change concentrates on English-specific neurons; switching them off helps ℓ answers. Secondary: each training language writes into its own language's neurons (the overlap matrix) | a precise, neuron-level cause |
| H9 | Training format matters | Paraphrase augmentation or document style changes transfer | rules the cheap answer in or out |
| H15 | A language direction exists | Steering the final layers toward ℓ turns found-but-unsaid facts into ℓ words | the fact is there, only the language is missing |
| H18 | The shortcut overtakes the concept | Transfer peaks early in training and then falls | a training-time cause, and a target for the fix |
| H19 | A new name has no multilingual home | Giving an entity a multilingual identity before teaching it facts in English raises transfer | the reading barrier, as a property of the concept graph |

### Theme D: how general it is

| ID | Hypothesis | Prediction |
|---|---|---|
| H10 | Size narrows the gap but does not close it | 1.5B > 7B > 14B relative gap, still well above 0 at 14B |
| H11 | Facts learned naturally in one language behave like taught ones | ECLeKTic facts show the same failure profile |
| H13 | You can't say what you can't translate | Items whose answer the base model cannot translate never transfer |

## 7. Design choices and why
**Languages: one per group, plus natural experiments**
- **Groups:**
  - German: same script as English, related;
  - Turkish: same script, unrelated;
  - Russian and Hindi: different scripts, related;
  - Chinese: different script, unrelated, with a lot of Chinese in Qwen's pretraining;
  - Assamese: rare, always reported.
- **Carried over at no training cost:** French and Spanish.
- **Natural experiments:**
  - Urdu: the same spoken language as Hindi, different script;
  - Traditional Chinese: the same language as Simplified, different characters.

  They separate script from language far more cleanly than comparing different languages can.
- **The language map** uses 35 languages: reading text only, so it is cheap. It includes Serbian–Croatian and
  Turkish–Kazakh.

**Models**
- Qwen-7B and Llama-8B: everything.
- Weight and neuron analysis on every trained arm, so changes can be compared across:
  - training languages (EN, RU, ZH, HI);
  - methods (LoRA, full FT, layer bands, OCD-S2, RD-K4, translate-train, Chua, anchoring, MEMIT, AlphaEdit);
  - models (Qwen 1.5B / 7B / 14B, Llama, Gemma), compared at relative depth.

  This includes the weights as numbers (per-layer change sizes and distributions), a change map for every MLP neuron, and which language's neurons each method writes into.
- The team's Gemma (or Mistral): a third family.
- Qwen 1.5B and 14B: scale.

**Data without LLMs**
- NLLB-200 translation, with a back-translation filter (chrF ≥ 50).
- Wikidata labels and aliases.
- OpenCC for Traditional Chinese.
- ICU for transliteration.

**Metrics**
- Paired ranking, because guesses can't win it.
- Effect share: knowing vs saying.
- LPI: the pull toward the English word.
- A language-aware generation judge: Russian lemmas, Turkish suffixes, any digit system.

**Controls a reviewer will ask for**
- **General drift or this fact?** The native-fact ΔLPI separates a general English drift caused by fine-tuning from a pull that belongs to the new fact.
- **Training luck:** a second training seed for T1 and T7 (Qwen-7B). Method differences are always shown next to the seed-to-seed difference.
- **Instruction tuning:** the base models' geometry, plus T1 on the base Qwen-7B. This tests whether the English pull comes from pretraining or from instruction tuning.
- **Per relation:** every table is also split per relation and per answer class.

**Statistics**
- Entity-clustered bootstrap.
- Holm correction over the 21 primary tests.
- Teacher-normalisation, so each language is judged against what the model can do with the fact in front of it.

## 8. What could be striking (possibilities, not results)
- **"A cross-lingual tip of the tongue":** the model recognises "Лион" when shown it, but cannot produce it (H21).
- **"Taught facts are stored like a beginner's vocabulary":** tied to the English word (H2), with the predicted
  asymmetry (H5).
- **"Two barriers":** even digits drop, so the model partly fails to read; words drop further, so it also fails to say
  (H20).
- **"Script, not language":** a fact taught in Hindi does not reach Urdu, though they are one spoken language (H6).
- **"The model's map of languages":** a family tree or a script map (H14), with Hindi–Urdu and Serbian–Croatian as the
  test cases.
- **"Qwen thinks partly in Chinese"** (H12).
- **"A new name has no home":** a multilingual identity unlocks later English-only facts (H19).
- **"The shortcut wins over time":** transfer appears early and then fades (H18).
- **"Nature does the same":** facts the model learned in pretraining in only one language fail the same way (H11).
- **"Facts are filed under the language they were taught in":** a fact taught in Russian is written into Russian neurons, a fact taught in English into English neurons, while multilingual distillation spreads it out (the M7 overlap matrix).

## 9. Paper outline (8 pages) and figures
1. **Introduction:** the phenomenon, the read / find / say framework, the human parallel, contributions.
2. **Setup:** paired worlds, languages, formats, metrics.
3. **The phenomenon:**
   - recognition-to-recall ladder (Fig. 1);
   - two barriers by answer class (Fig. 11);
   - transfer matrix (Fig. 7).
4. **Where meaning and language live:**
   - meaning vs language per layer (Fig. 4);
   - the language map (Fig. 5);
   - the inner language (Fig. 6).
5. **Where the new fact lives:**
   - read / find / say (Fig. 2);
   - conversion curves (Fig. 3);
   - dynamics (Fig. 8);
   - weights (Fig. 9);
   - depth (Fig. 13);
   - neurons (Fig. 14);
   - anchoring (Fig. 10).
6. **What decides transfer:**
   - the transfer model and scatters (Fig. 12);
   - scale and family (Fig. 16);
   - ECLeKTic.
7. **Fixes on real benchmarks:** existing fixes (Fig. 15), and our method (Part S, pending).
8. **Discussion:** knowing vs saying; what LLM "bilingual memory" looks like.

**Appendix:** everything else, including all per-language tables and the cut list as applied.

## 10. From findings to the solution (Part S, on hold; 5 H200-hours)
The owner picks the solution after the study. Its evidence table:
- read / find / say shares, FT-EN vs RD-K4;
- the best training band;
- the anchoring effect;
- whether transfer peaks early;
- the language-subspace energy of each method's weight change;
- which languages RD-K4 leaves behind.

The solution must be one unified training objective that acts at the step the data says is broken, not a stack of
heuristics.

## 11. Risks and how the design handles them

| Risk | Handling |
|---|---|
| The logit lens is unreliable in early layers | Used only from 50% depth and restricted to the answer pool; patching confirms causally |
| The Assamese teacher is near chance | Teacher-normalisation; reported anyway, as a finding about the limit set by language competence |
| Position bias with shown options | All cyclic option orders, averaged |
| Few languages for language-level claims | Item-level regression; the 35-language map for geometry; careful wording |
| Judge errors in inflected languages | Judge v2 (lemmas, suffixes, digits), plus v1 for continuity |
| Hindi and Urdu differ in resources | Teacher-normalised comparison |
| Many tests | Holm correction over 21 primary tests; the rest descriptive |
| Budget overrun | Timing rule after the first job, and a fixed cut list |
| Differences that are only training luck | A second training seed; seed-to-seed difference shown next to every method difference |
| The English pull is a side effect of instruction tuning | Base-model geometry, plus T1 on the base model |
| The English pull is a general drift, not about the fact | Native-fact ΔLPI control (H2's primary statistic subtracts it) |

## 12. Unreviewed work (cite; never rely on as evidence)
- Knowing–Using Gap (2607.08393);
- Nief et al. (Dynamic Weight Grafting);
- CLKTX (2611.37344; used only as a benchmark);
- ECLeKTic (2502.21228; used as a benchmark);
- Lim, Aji and Cohn (2505.13141);
- Schut et al. ("Do Multilingual LLMs Think in English?", ICLR 2025 workshop);
- RomanLens (2502.07424);
- tuned lens (Belrose et al. 2023);
- Gani, "Double Dissociation in Weight Space" (methods only);
- LEGIBLE (2611.01519);
- SLEA (2612.16371);
- Geometric Bottlenecks (2611.10646).

## 13. Compute and time
- **GPU:** about 16.4 H200-hours planned, hard cap 17, on 6 VMs. That is about ₹7,100 at ₹435 per hour, ₹7,400 at
  the cap.
- **Time:**
  - about 3–4 hours of coding on the laptop with parallel subagents;
  - about 3 hours of wall-clock on the GPUs;
  - then the report and the paper.
- **Afterwards:** the solution gets its own 5 H200-hours.
