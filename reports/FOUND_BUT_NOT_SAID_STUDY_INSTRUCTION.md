# FINAL OWNER INSTRUCTION v4: the "Found but Not Said" study (31 Dec 2026)
**Version 4.2, final (05:15 IST).** It supersedes v4 (04:55) and v4.1 (05:05).
- **4.1:** the weight and neuron analysis covers every training language, method and model (§7: M6, M7 and M10).
- **4.2 adds four controls:**
  - the native-fact control that decides H2 (§3 L);
  - a second training seed and base-model runs (§6);
  - per-relation tables;
  - a release package (§12).

This replaces every earlier owner message, including v3 (`FINAL_REPORT_AND_PAPER_INSTRUCTION.md`).
If Part A of v3 (report and paper assets, no GPU) is running or done, keep it and its outputs.

**Read `FOUND_BUT_NOT_SAID_PROJECT.md` first.** It explains why each experiment exists and what each outcome
means. This file says exactly what to run.

## Status and limits
- **Approval.** The owner approved this study on 31 Dec 2026. Run it unattended.
- **No gates.** Run everything listed and report every result as found.
- **Budget:**
  - plan about 16 billed H200-hours (the owner's 15, with the agreed ±2); hard cap 17 for the whole study, including
    setup and reruns;
  - a separate 5 H200-hours is reserved for the solution (Part S, §13), which is ON HOLD. Never spend it here.
- **VMs:** at most 6 at once. Touch no instance you did not create.
- **Fixed definitions.** Every definition, split, seed, metric and threshold in this file is fixed now.
  - Never change one after results exist.
  - If something is impossible as written, log the smallest workable change in `DECISIONS_LOG.md` before you run it.
- **Token:** HF_TOKEN is set only as an environment variable on VMs. Never write it to a file, log, repo or report.
- **Gemma:** apply the team's Gemma scorer patch before any Gemma run.
- **Copies to the laptop:** at most 250 MB in total (it has about 0.9 GB free). Copy no weights, except LoRA adapters
  of at most 50 MB for T1 and T7 on Qwen-7B.
- **Borrowed methods are implemented faithfully.** Read each paper's method section, and use the authors' code where
  it exists.
- **Hard stops:** only for a non-finite loss or a solver failure. Fix a bug once, with a regression test. For any
  other choice, decide by this file, log it and continue.

---

## 0. Record first (`DECISIONS_LOG.md`; commit before any GPU work)
- **The question.** After an LLM learns a new fact in English, where and in what form is that fact stored? Why can it
  find the fact from a question in another language but not say the answer in that language?
- **The framework.** Answering in language ℓ takes three steps:
  - **Read:** recognise the entity in an ℓ sentence and pull up what is stored about it;
  - **Find:** extract the asked relation's value;
  - **Say:** turn the found value into the ℓ word.
  
  Every test below either switches off one step, or tells which step failed.
- **Hypotheses H1–H21** with their primary statistics: copy the table in §9.
- **Phase 1 facts to carry into the paper,** each with its source report:
  - 1.5B: Russian question with English answer words 58.9 vs Russian answer words 15.9 (paired ranking);
  - 1.5B years: English 51.6 vs Russian 35.9;
  - 7B/8B, CTW run: plain FT EN 93.8 / 89.5 vs the 6-language mean 41.1 / 47.6; free generation 42.0 / 39.5;
  - OCD-S2 70.7 / 85.4; RD-K4 73.6 / 81.3; teacher 87.0 / 96.8;
  - the English label is the top answer for 49–82% of items;
  - the CTW run's pre-registered NO-GO (its locality gate G4) stays on record.

## 1. Models
- **Main** (every part runs on both): Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.
- **Third family:** the team's Gemma model, with the scorer patch. If its smoke test does not finish in 30 minutes,
  switch to Mistral-7B-Instruct-v0.3 and log it.
- **Scale:** Qwen2.5-1.5B-Instruct and Qwen2.5-14B-Instruct.
  - For 1.5B, reuse the Phase 1 adapters only if their recipe matches §6; otherwise retrain.
- Record every model's exact Hugging Face revision.

## 2. Languages and data
**Source language:** English (EN).

**Test languages.** "Related" means Indo-European. Main languages get every test.

| Group | Language (code) | Script | Role |
|---|---|---|---|
| Same script, related | German (de) | Latin | main |
| Same script, related | French (fr), Spanish (es) | Latin | carried over: Core battery only |
| Same script, unrelated | Turkish (tr) | Latin | main |
| Different script, related | Russian (ru) | Cyrillic | main |
| Different script, related | Hindi (hi) | Devanagari | main |
| Natural experiment | Urdu (ur) | Perso-Arabic | evaluation only: the same spoken language as Hindi, in a different script |
| Different script, unrelated | Chinese, Simplified (zh) | Han | main |
| Natural experiment | Chinese, Traditional (zh-Hant) | Han, traditional forms | evaluation only: the same language with different characters |
| Rare | Assamese (as) | Bengali-Assamese | main; always reported, never dropped |

**Language-map languages** (Part G only; reading FLORES text, no training). 35 FLORES-200 languages:
- **Germanic and Romance:** eng_Latn, deu_Latn, nld_Latn, swe_Latn, fra_Latn, spa_Latn, ita_Latn, por_Latn;
- **Slavic:** rus_Cyrl, ukr_Cyrl, pol_Latn, ces_Latn, srp_Cyrl, hrv_Latn;
- **Indo-Iranian:** hin_Deva, urd_Arab, mar_Deva, ben_Beng, asm_Beng, pes_Arab;
- **Semitic:** arb_Arab, heb_Hebr;
- **Turkic:** tur_Latn, azj_Latn, kaz_Cyrl;
- **East Asian:** zho_Hans, zho_Hant, jpn_Jpan, kor_Hang;
- **Other:** ind_Latn, vie_Latn, swh_Latn, fin_Latn, hun_Latn, tam_Taml.

**Natural-experiment pairs:**
- hin–urd: one spoken language, two scripts;
- srp–hrv: nearly one language, two scripts;
- zho_Hans–zho_Hant: one language, two character sets;
- rus–ukr: related languages, same script;
- ben–asm: closely related languages, same script;
- tur–azj–kaz: one family, Latin vs Cyrillic.

**Facts.** The Phase 1 synthetic data, unchanged:
- invented companies, each with 4 of the 6 relations: headquarters country, founding city, founding year, sponsored
  sport, logo colour, mascot animal;
- worlds A and B, with 2 of the 4 facts changed;
- splits: P1 and P2 (100 entities each, for final numbers); dev (seed 300101), on which every choice of layer, α or
  band is made;
- entity names stay in Latin script in every language, except in test F10.

**Answer classes** (for H20):
- number: founding year, written with the same digits in every language;
- proper noun: country, city;
- common noun: sport, colour, animal.

**No LLM writes any data.**
- **Templates for new languages (tr, ur, as):**
  - translate the Phase 1 English templates with NLLB-200 3.3B;
  - keep a template only if its back-translation to English scores chrF ≥ 50 and the entity placeholder survives.
- **zh-Hant templates:** convert the zh templates with OpenCC (s2t), a deterministic converter.
- **New prompt frames** use the same pipeline: the yes/no question, "Answer in English.", the shown-options frame and
  the anchoring sentences (§6).
- **Answer labels and aliases:**
  - from Wikidata, by QID, for every pool value in every test language;
  - a value with no label in a language is dropped from that language's pool, and logged;
  - a missing zh-Hant label falls back to the OpenCC conversion of the zh label, flagged as such.
- **Numerals:**
  - ranking uses Western digits, as in Phase 1;
  - the generation judge also accepts native digits (Devanagari for hi, Extended Arabic-Indic for ur, Bengali for as)
    and a trailing 年 for zh and zh-Hant.
- **Yes/no words** (fixed list; score their first tokens):

  | Language | Yes / No |
  |---|---|
  | en | Yes / No |
  | de | Ja / Nein |
  | fr | Oui / Non |
  | es | Sí / No |
  | tr | Evet / Hayır |
  | ru | Да / Нет |
  | hi | हाँ / नहीं |
  | ur | ہاں / نہیں |
  | zh, zh-Hant | 是 / 否 |
  | as | হয় / নহয় |

- **Transliteration** (F10 only): ICU transforms via PyICU. It is deterministic; label it approximate.
  - ru: Latin-Cyrillic;
  - hi: Latin-Devanagari;
  - ur: Latin-Arabic;
  - as: Latin-Bengali.
- **Record per language:** template count, value coverage per relation, pool size and chance, and the teacher
  ceiling (the fact given in the prompt).

**Other data**
- **Native facts** (the healthy reference):
  - mLAMA parallel items that the parent answers correctly in every main language mLAMA covers (log which);
  - cap 300; dev 100 / test 200;
  - Assamese is probably missing from mLAMA: log it.
- **ECLeKTic:** facts known in only one language. Analysis only (H11), in the languages it covers.
- **Prose:** FLORES-200 (flores_plus).
  - dev: Part G and LAPE;
  - devtest: 200 sentences per language, for damage.
- **Benchmarks:** §8.

## 3. Metrics (fixed now)
Every score uses the Phase 1 scorer and chat wrappers.

**Speed.** Score candidates from a cached prompt prefix: run the prompt once, then each candidate from the cached
state. A unit test must show this matches full scoring within 2e-4.

**R. Ranking accuracy.**
- For a question in language ℓ, score every value in the relation's pool by the summed log-probability of its label
  in label language λ, as the continuation. The top-scoring value is the answer.
  - λ = ℓ: "target words" (the headline);
  - λ = EN: "English words".
- **Paired:** an item counts only if it is right in both the world-A model and the world-B model.
- **Chance:** the accuracy of a uniform-random scorer on the same pools and items (10,000 simulations), reported per
  language.
- **Chance-corrected accuracy** = (acc − chance) / (1 − chance). Use it whenever formats with different chance are
  compared.
- **Teacher-normalised accuracy** = chance-corrected accuracy ÷ the chance-corrected teacher accuracy in the same
  language. Use it whenever languages are compared with each other.

**E. Effect share** (the continuous measure of how much knowing reaches saying).
- For a changed fact with world answers a and b, and both labels in λ:
  - s = log P(a | q) − log P(b | q);
  - Δ = s(model A) − s(model B), i.e. how strongly the answer follows the world switch.
- Effect share(ℓ, λ) = mean Δ(ℓ, λ) / mean Δ(EN, EN), over the same items, with a CI.
  - With λ = EN on ℓ questions, it measures whether the fact is **found** from an ℓ question.
  - With λ = ℓ, it measures whether the fact reaches the ℓ **word**.
  - The difference between the two is the **unsaid part**.

**L. Language preference index (LPI).**
- Use ℓ questions whose gold value has different target and English labels.
- LPI = log P(target label) − log P(English label).
- Report:
  - ΔLPI = LPI(trained model) − LPI(parent), on the same items: did training push the model toward the English word?
  - the LPI of native facts with the same answer value, where available (a matched reference).
  - **The control that decides H2:** ΔLPI on native facts (mLAMA, the same trained model vs the parent), and the
    output-language share of F1 answers to native-fact questions, before and after training.
    - If native facts shift toward English as much as taught facts do, the pull is a general English drift caused by
      the fine-tuning.
    - If only taught facts shift, the pull belongs to the new fact.
    - Fact-specific pull = ΔLPI(taught) − ΔLPI(native).

**G. Generation.**
- Greedy, 24 new tokens, 200 changed-fact items per language, from the world-A model. Where a test says paired, also
  run world B.
- **Judge v2** (language-aware, fixed now):
  - normalise with NFKC, lowercase, strip punctuation;
  - ru: lemmatise with pymorphy3 and match lemmas;
  - de, fr, es, tr, hi, ur, as: match the label at the start of a word, allowing at most 4 extra characters after it
    (case endings); for tr, also allow them after an apostrophe;
  - zh and zh-Hant: substring match;
  - years: any digit system, with or without 年.
- **Categories:**
  - right-target: the target label or an alias;
  - right-English: the English label, in a non-English answer;
  - right-other-form: the ICU transliteration of the English label, or the label in a third language;
  - wrong-value: another pool value, in any language;
  - other or empty.
- For the headline arms, also report judge v1 (the Phase 1 strict judge, 16 tokens), for continuity.

**S. Statistics.**
- Every CI uses the entity-clustered bootstrap: 2,000 draws, seed 270129.
- Paired method differences use the same draws.
- Hypothesis tests: §9 (Holm correction over 21 primary tests).

**D. Damage.**
- native facts (test split, all main languages);
- unrelated synthetic entities (the exact Phase 1 definition);
- supplied-fact paired accuracy;
- FLORES prose, per language: per-token KL to the parent and the NLL ratio.

## 4. Part E: the question-format battery
**Purpose:** each format switches off one step of Read → Find → Say (project file §4). Every format runs on
P1 × worlds A and B (paired), unless marked.

| ID | Format | How it is built | Score |
|---|---|---|---|
| F1 | Write the answer | ℓ question, greedy | G categories |
| F2 | Write, answer in English | ℓ question + "Answer in English." (translated frame) | judged against English labels |
| F3 | Ranking, target words | R with λ = ℓ | paired |
| F4 | Ranking, English words | R with λ = EN, on the ℓ question | paired |
| F5 | Shown options, 4, target words | see below | paired |
| F6 | Shown options, 4, English words | as F5, labels in EN | paired |
| F7 | Shown options, 2, target words | options = a and b only, both orders | paired |
| F8 | Shown options, mixed | (i) gold in ℓ, the others in EN; (ii) gold in EN, the others in ℓ | paired; the pull of the English word in recognition |
| F9 | Yes/no | see below | paired |
| F10 | Subject written in the target script | F3 and F1, with the entity name transliterated (ru, hi, ur, as) | paired / G |

**F5 in detail:**
- the ℓ question, then 4 options numbered 1–4, then "Answer with the number." (translated frame);
- the 4 options always contain both world answers a and b, plus 2 distractors from the pool (seed 310101);
- score the digit tokens, averaged over the 4 cyclic orders of the options.

**F9 in detail:**
- ask "Is {e}'s {relation} {v}?", once with v = a and once with v = b;
- an item is correct when P(yes) − P(no) has the right sign for both v, in both worlds.

**Derived from the F3 and F4 scores, at no extra cost:**
- **option count:** F3 restricted to {a, b}, to the 4 F5 values, and to the full pool;
- **conflict pairs:**
  - gold in ℓ vs the other world's answer in EN;
  - gold in EN vs the other world's answer in ℓ;
- effect share and LPI.

**Recognition-minus-recall index** (per language):
- = (F7 share of EN) − (F1 share of EN);
- "share of EN" = chance-corrected accuracy in ℓ ÷ chance-corrected accuracy in EN, for the same model.

**Who gets which battery:**
- **Full battery** (F1–F10; the teacher gets F1–F9):
  - parent, teacher, T1, T3, T4, T5, T6, T7, A-ML and A-EN, on Qwen-7B and Llama-8B;
  - T1 and T7 on Gemma and Qwen-14B;
  - languages: EN and the main languages.
- **Core** (F1, F3, F4 and what derives from them): every other arm, in every test language.
- **Extras for the natural experiments:**
  - ur gets F1, F3, F4 and F5 for T1 and T5;
  - zh-Hant gets the same for T1 and T4.

## 5. Part G: geometry of meaning and language in the base models (no training)
**Coverage per parent model:**
- Qwen-7B and Llama-8B: G1–G6;
- Gemma: G1–G5;
- Qwen-14B: G1–G3;
- Qwen-1.5B: G1 and G2.

**Conventions:**
- A hidden state is the residual stream after a block.
- A sentence state is the mean over the sentence's tokens (no special tokens); also report the last token's state
  separately.
- Before every cosine, subtract that layer's global mean state over all sentences in all languages.
- Sample: FLORES dev, the first 300 sentences, in all 35 map languages.

**G1. Meaning vs language, layer by layer**
- **S_meaning(X, l):** mean cosine between parallel sentences in EN and X at layer l.
- **S_language(X, l):** mean cosine between non-parallel sentence pairs within X.
- **Retrieval(X, l):** top-1 accuracy of finding the parallel EN sentence among the 300, averaged over both
  directions.
- **Language-ID probe** per layer: logistic regression, 5-fold, 35 classes. Add a control task (Hewitt and Liang,
  EMNLP 2019) to measure selectivity.
- **Language-neutral variant:** subtract each language's own mean (Chang et al., EMNLP 2022), then recompute.
- **The bridge of X:**
  - the layers where Retrieval(X, l) ≥ 0.8 × its maximum over l;
  - entry = the first bridge layer, exit = the last;
  - bridge width = number of bridge layers ÷ number of layers;
  - also report the crossover layers where S_meaning > S_language.

**G2. Language map**
- **Distance** per pair and layer:
  - 1 − linear CKA (Kornblith et al., ICML 2019) between the two languages' 300 × d matrices, with parallel rows;
  - and the cosine distance between their centroids.
- **Trees** (average linkage) at 25% depth, at each model's bridge-peak layer (maximum mean retrieval) and at 90%
  depth.
- **Comparison with lang2vec** (URIEL; Littell et al., EACL 2017):
  - genetic, syntactic (syntax_knn), phonological and geographic distances, plus a same-script indicator;
  - Mantel test per layer, 10,000 permutations;
  - partial Mantel tests: family controlling for script, and script controlling for family.
- **Natural-experiment pairs** (§2): their distance percentile among all pairs, per layer.

**G3. Inner (latent) language**
- Use the protocol and code of Wendler et al. (ACL 2024; github.com/epfl-dlab/llm-latent-language): translation and
  cloze tasks with single-token words.
- **Language pairs:**
  - pairs where neither input nor output is EN or ZH (fr→de, ru→hi, de→ru, and tr→fr if token filtering allows);
  - plus pairs with ZH output.
- **Per layer:** the logit-lens probability on the EN version, the ZH version and the output-language version of the
  answer.
- **Models:** Qwen-7B, Llama-8B, Gemma, Qwen-14B.
- **H12 statistic:** mean ZH probability in the middle third of layers, Qwen minus Llama, on the tasks with no EN or
  ZH.

**G4. Language subspace**
- Per layer, run LDA on the 35-language FLORES states. This gives the language subspace (up to 34 dimensions).
- Report the share of variance explained by language (between-language ÷ total) per layer.
- Save the per-layer EN-vs-X LDA directions for M6.

**G5. Answer words** (every pool value × every test language)
- **(a)** tokens per label (fragmentation).
- **(b)** token Jaccard between the target label and the English label.
- **(c)** base translatability:
  - Dumas et al.'s (ACL 2025) few-shot word-translation prompt, EN→ℓ, greedy;
  - scored as exact match with any Wikidata label or alias.
- **(d)** name convergence per layer:
  - read each value word in ℓ and in EN with the carrier prompt "Word: {label}";
  - match the ℓ reading to the EN readings by cosine, and report the rank of the right value.
- **(e)** native concept centroid per value per layer:
  - the mean state of the value word over all main languages (Dumas et al. style);
  - centred by the relation's mean;
  - saved for M4.

**G6. Healthy reference** ("Paths Not Taken"; Lu et al., EMNLP 2025)
- On native facts in our main languages, run their split of errors into "not found" vs "found but mistranslated".
- Run their two interventions: the recall task vector and the translation difference vector.
- Follow their method section, and use their code if it is released.

## 6. Part T: training arms
**Recipes**
- **Every LoRA arm:** the Phase 1 W0 recipe:
  - r16, α32, all attention and MLP projections, lr 2e-4;
  - answer-only cross-entropy, batch 32, 5% warmup, clip 1;
  - the recorded step count.
- **Full FT:** the Phase 1 recipe: lr 1e-5, FP32 master weights with bf16 autocast.
- **OCD-S2 and RD-K4:** the recorded recipes.
- **Logging:** every step's loss, and the per-layer gradient norm.

**States**
- Every arm: P1 × A/B.
- Headline arms (T1, T6, T7, T8, T10, T11): also P2 × A/B.

**Checkpoints:** every 10 steps for T1, T3 and T7, on P1-A and P1-B.

**Tier 1** (both main models unless marked)

| ID | Arm | Data | Why |
|---|---|---|---|
| T1 | FT-EN | English QA | standard practice; checkpoints |
| T3 | FT-RU | Russian QA only (questions and answers) | transfer matrix, H5; checkpoints |
| T4 | FT-ZH | Chinese QA only | transfer matrix; H12 (Qwen vs Llama); zh→zh-Hant |
| T5 | FT-HI | Hindi QA only | transfer matrix; the hi→ur script test (H6) |
| T6 | OCD-S2 | recorded recipe (self-written DE and RU questions) | best earlier method |
| T7 | RD-K4 | recorded recipe; log its 4 languages, and which test languages are seen vs held out | best earlier method; checkpoints |
| T8 | Full fine-tuning | English QA | is LoRA the cause? |
| T9a / T9b / T9c | LoRA only in the bottom / middle / top third of blocks | English QA, same steps. If EN accuracy < 0.8 × T1's, double the steps once and log it | where the writing must happen (H4; the solution) |
| T10 | Translate-train | English + NLLB DE and RU QA (recorded recipe) | baseline (see the Qwen fix below) |
| T11 | Chua et al. (COLM 2025) mixed-language FT, then FT-EN | their published recipe and code (github.com/google-research/crosslingual-knowledge-barriers) | the published fix |
| T12a | A-ML: anchoring, multilingual | below | H19 |
| T12b | A-EN: anchoring, English control | below | H19 control |
| T13 | Document style: 5 English declarative paraphrases per fact, next-token loss | Qwen only | H9 |
| T14 | Paraphrase-augmented FT-EN: 10 English paraphrases, sentence-order shuffling (Allen-Zhu and Li, ICML 2024) | Qwen only | H9 |
| T19 | Long FT-EN: the T1 recipe with 3× the steps | Qwen only | does transfer ever appear with more training? (H18) |

**T10 on Qwen:** fix the earlier non-finite loss with FP32 master weights, lr 1e-4, and dropping empty strings. Retry
once.

**Breadth**
- Gemma: T1, T6, T7 (P1+P2 × A/B).
- Qwen-14B: T1, T7 (P1 × A/B).
- Qwen-1.5B: T1, T7 (P1 × A/B).

**Controls for training luck and for instruction tuning** (Qwen; on VM c-edit)
- **Second training seed:** T1 and T7 on Qwen-7B again, with training seed +1 (P1 × A/B), Core battery and M6.
  - Report the seed-to-seed difference next to every method difference.
  - A method difference smaller than the seed difference is described as "within training noise".
- **Base model:**
  - G1 and G3 on Qwen2.5-7B (base) and Llama-3.1-8B (base): does instruction tuning change the bridge or the inner
    language?
  - T1 on Qwen2.5-7B (base), P1 × A/B, with the plain wrapper "Question: … Answer:" in place of the chat template; Core
    battery and M6.
  - This tells whether the English pull comes from pretraining or from instruction tuning.

**Tier 2:** start an item only if the projected study total stays ≤ 17 H200-h. In this order:
1. T13 and T14 on Llama;
2. FT-DE, FT-TR and FT-AS sources on Qwen;
3. T15 MLP-only LoRA and T16 attention-only LoRA;
4. T17 LoRA r256 and DoRA (r16);
5. T18 code set, FT-EN:
   - 100 entities, generator seed 300201;
   - one relation whose values are meaningless strings, identical in every language.

**Anchoring (T12), fixed now**
- **Anchored entities:** a random half of the P1 entities (seed 310102). The rest are unanchored.
- **Identity text** for an anchored entity e:
  - three English sentences that only say e exists and is a company: "{e} is a company.", "{e} is the name of a
    company.", "People know the company {e}.";
  - for ru, hi, ur and as, one more sentence giving its transliterated spelling: "{e} is written {translit(e)}.";
  - translated into every main test language with the §2 pipeline;
  - it contains no relation word and no value label. A unit test checks every label in every language.
- **A-ML:**
  - stage 1: LoRA next-token training on the identity texts, in all main languages plus EN, for the anchored entities
    (2 epochs);
  - stage 2: the T1 recipe on all P1 facts (English only), continuing the same LoRA.
- **A-EN:** identical, except stage 1 is English only, repeated to match the token count of A-ML's stage 1.
- **Primary statistic (H19):** a difference-in-differences on non-EN ranking accuracy (F3, paired, main languages):
  - [anchored − unanchored] in A-ML, minus [anchored − unanchored] in A-EN;
  - with an entity-clustered CI.

## 7. Part M: mechanism on the trained models
**Scope**
- Qwen-7B and Llama-8B, all of M1–M10: parent (native facts), teacher, T1, T3, T6 and T7.
- Qwen-7B and Llama-8B, on their own VM:
  - M1, M2, M6, M7 (overlap matrix only) and M8: T4, T5, T8, T9a–c and A-ML;
  - M6 and M7 (overlap matrix only): T10, T11 and A-EN.
- Part C's MEMIT and AlphaEdit: M6 and M7 (overlap matrix only), on c-edit.
- Gemma: M1, M2, M6 and M7 (overlap matrix only), for T1, T6 and T7.
- Qwen-14B: M1, M2, M6 and M7 (overlap matrix only), for T1 and T7.
- Qwen-1.5B: M6, for T1 and T7.
- **LAPE neuron sets** (M7) are computed once per model, on that model's first VM, right after Part G. They are small
  index lists: push them to branch `study-v4`; other VMs pull them.
- Languages: EN plus the main languages.
- State: P1-A for single-world analyses; P1-A and P1-B for paired ones.
- Every layer choice is made on dev.

**M1. Conversion curves** (logit lens, restricted to the pool), per layer, at the final position:
- the rank of the gold value among the pool values, decoding each value by the first token of its EN label, and
  separately by the first token of its target label;
- the probability of those first tokens (over the full vocabulary).
- **Found layer:** the first layer at or above 50% depth where the gold value is top-1 among the pool, in either form.
- **Converted:** the target form outranks the EN form at the last layer.

**M2. Read / Find / Say decomposition** (a fixed procedure; it extends Lu et al. 2025 to taught facts). Apply it to
every item that F3 gets wrong in that world's model.
- **Found?** The gold value is top-1 among the pool, in either form, at any layer from 50% depth to the third-last
  layer (M1).
- **Read rescue:**
  - copy the entity-token states (all entity tokens, layers 0 to 50% depth) from the same model's EN-question run into
    the ℓ run;
  - the entity token ids must be identical in both runs (assert it).
- **Find rescue:**
  - copy the final-position state at one middle layer from the EN run;
  - the layer is chosen on dev, from 40–60% depth, by maximum rescue for T1 on ru.
- **Say rescue:** add Lu et al.'s translation difference vector at the final position (their layer rule, chosen on
  dev).
- **What counts:** a rescue counts only if the target-word ranking (F3) becomes right. Report rescues into the English
  word separately.
- **Assignment, in this order:**
  1. found → Say failure;
  2. not found, and Read rescue works → Read failure;
  3. not found, and only Find rescue works → Find failure;
  4. otherwise → unresolved.
- **Report:**
  - the shares per arm × language, with CIs;
  - each rescue rate on its own;
  - the same on native facts (mLAMA) and on ECLeKTic facts;
  - a sanity check that the patches flip at most 5% of correctly answered items.

**M3. Lu et al.'s interventions as tests**
- Apply their recall task vector and translation difference vector to T1, T6, T7 and native facts. Report the gains
  per language.
- If taught facts are rescued much less than native facts, the taught fact lacks the path the model uses for native
  facts (H2).

**M4. Geometry of the new fact**
- **Meaning-vs-language index for taught facts,** per layer: the cosine between the final-position states of the same
  fact asked in EN and in ℓ, minus the cosine between different facts asked in ℓ.
- **Concept alignment,** per layer: how often the final-position state's nearest native concept centroid (G5e) is the
  gold value.
- **Cross-lingual probe:**
  - a logistic probe on EN-question final-position states that predicts the gold value;
  - train on half of the entities, test on the other half;
  - tested on ℓ-question states, per layer, with a control task for selectivity.
- **Panels** (fixed seeds): PCA of final-position states at three layers (25% depth, the bridge peak, 90% depth),
  coloured by language and by gold value. Compare T1, T7 and native facts.
- **Per-item scatter:** x = cross-lingual state similarity at the bridge-peak layer; y = effect share (λ = ℓ); one
  colour per arm.

**M5. Causal tracing and attention knockout**
- Causal tracing (Meng et al., NeurIPS 2022), faithfully: noise of 3× the embedding standard deviation on the subject
  tokens; restore one layer and one position at a time.
- Attention knockout (Geva et al., EMNLP 2023): block the final position from attending to the entity tokens, in
  sliding 9-layer windows.
- Native, T1 and T6 facts; EN, ru and zh questions; 50 facts. Show heatmaps.

**M6. Weight space.** Every trained arm in the scope above, so weight changes can be compared:
- across **training languages:** T1 EN, T3 RU, T4 ZH, T5 HI;
- across **methods:** LoRA, full FT, the three bands, OCD-S2, RD-K4, translate-train, Chua, anchoring, MEMIT, AlphaEdit;
- across **models:** Qwen 1.5B / 7B / 14B, Llama-8B, Gemma.

What to compute:
- **The weights as numbers, per layer × module:**
  - ΔW (for LoRA, ΔW = scale · BA; for full FT and editors, the exact difference from the parent);
  - its Frobenius norm, and the relative change ‖ΔW‖ / ‖W‖;
  - mean |Δ|, max |Δ|, and kurtosis of the entries;
  - a histogram of the entries for 3 layers (25%, 50% and 90% depth).
- **The neuron-level change map** (every MLP neuron, every layer):
  - a neuron's change = the norm of its row change in the gate and up projections, plus the norm of its column change
    in the down projection;
  - the top 1% most-changed neurons per arm;
  - the Jaccard overlap of those sets between every pair of arms, against layer-matched random sets.
- **Comparisons across models:** to compare models of different depth, use relative depth (layer ÷ number of layers).
- Effective rank (entropy of the normalised singular values) and the top-8 singular directions.
- **Delta logit lens:**
  - unembed the top-8 output directions of each MLP down-projection ΔW and each attention-output ΔW;
  - report the share of the top-50 promoted tokens that are first tokens of EN labels of pool values, of target labels
    (per language), or something else.
- **Language-subspace energy:** the share of the output-direction energy that lies inside G4's language subspace,
  against random subspaces of the same dimension (100 draws).
- **Principal angles** between ΔW subspaces, per layer:
  - across training languages: T1 vs T3 vs T4 vs T5;
  - across methods: T1 vs T6 vs T7 vs T8 vs T10 vs T11;
  - control: T1 world A vs T1 world B (the same recipe with different facts).
- **Gradient norm** per layer band over the T1 and T7 checkpoints.

**M7. Language neurons** (LAPE; Tang et al., ACL 2024, with their thresholds), on FLORES dev, all main languages
- A layer histogram per language. Also report the overlap of each pair of languages' neuron sets.
- **Overlap matrix: which language's neurons does each method write into?**
  - rows: every arm in the M6 scope (training languages, methods and models);
  - columns: the neuron sets of EN, DE, TR, RU, HI, ZH and AS;
  - cell = that arm's share of neuron-level change (M6) on that language's neurons ÷ the share on layer-matched random
    sets (3 seeds);
  - **prediction:** a diagonal pattern. Facts taught in RU land on RU neurons, facts taught in EN on EN neurons, and
    multilingual distillation spreads over many. This is secondary to H8.
- H8's primary statistic stays: T1's share on EN-specific neurons vs random.
- **Causal tests:**
  - deactivate EN-specific neurons in T1 when it is asked in ℓ: how does F3 target accuracy change?
  - the mirror test: deactivate RU-specific neurons in T3 (taught in RU) when it is asked in EN;
  - deactivate ℓ-specific neurons: how does the output-language share change? (This validates the neuron sets.)
  - random neuron controls for both.

**M8. Depth of the trained change**
- For T1, T6, T7 and T8, keep the trained change only in layers ≥ k (and, separately, ≤ k), for 8 evenly spaced
  values of k.
- Report EN and non-EN accuracy curves.
- **H4 statistic:** the smallest k at which keeping layers ≥ k retains 90% of EN accuracy.

**M9. Language steering** (H15; the style of Tang et al. and Kojima et al., NAACL 2024)
- **Direction:** the mean final-position state of ℓ minus that of EN, on FLORES dev, at each layer in the top third.
- **Intervention:** add α × direction at the final position of ℓ questions on T1, with α ∈ {1, 2, 4, 8} chosen on dev.
- **Report:**
  - rescue of Say failures;
  - damage on native facts and on EN;
  - a random-direction control of equal norm.

**M10. Training dynamics** (T1, T3 and T7 checkpoints)
- **At every checkpoint:**
  - F3 and F4 in the main languages;
  - F9 in ru, zh and hi;
  - effect share, ΔLPI and found rate (M1);
  - ΔW norm per layer band;
  - the neuron-level change map (M6): how much of the final top-1% neuron set is already in place, and the share of
    change on each language's LAPE neurons (M7). This shows in which order the language and the fact get written.
- **At 10, 25, 50, 75 and 100% of training:** the M2 decomposition on ru and zh.
- **H18 statistic:** does the non-EN effect share (λ = ℓ) peak before the last checkpoint, and end ≥ 3 points (with a
  CI) below that peak?

**ECLeKTic (H11)**
- On the base models, take facts known only in their source language.
- Run M1, M2 and LPI. In M2, the source-language question replaces the EN question as the patching source.
- Compare with taught facts.

## 8. Part C: baselines and existing benchmarks
**Baselines** (each faithful to its paper or repository)
- FT-EN (T1), translate-train (T10), and Chua et al. (T11).
- **Translate-test / self-translate:** the model translates the question into English, answers, and translates the
  answer back.
- **MEMIT and AlphaEdit:**
  - use the EasyEdit implementations and hparams;
  - covariance from 20,000 Wikipedia samples in fp16, computed once per model and cached;
  - edits in batches of 100, or 25 if memory runs out;
  - cap 40 minutes per model per editor; past that, report "not run: time".
- Lu et al.'s recall and translation vectors on T1 (inference only).
- Wang et al.'s (ACL 2025) linear shortcut on T1.
- In-context (teacher) and parent.

**Methods compared:** OCD-S2 (T6) and RD-K4 (T7).

**Benchmarks**
- **C1, synthetic:** every arm in every test language (Parts E and T).
- **C2, BMIKE-53 zsRE subset:** 500 edits, made in English (Tier 1). The CounterFact subset is Tier 2. Test in every
  study language that BMIKE-53 includes.
- **C3, CLKTX,** following its protocol (Tier 1). Our self-written questions use only DE and RU, so every CLKTX test
  language stays held out.
- **C4, MzsRE,** all 12 languages (Tier 2).
- **C5, MLaKE single-hop** (Tier 2).

**Arms on C2 and C3:** FT-EN, translate-train, Chua, self-translate, MEMIT, AlphaEdit, OCD-S2, RD-K4, teacher and
parent.

**Metrics:** efficacy, paraphrase, locality, generation exact match (judge v2), and prose KL and NLL ratio per language.

## 9. Analysis plan and hypotheses
**Each hypothesis has one pre-registered primary statistic.**
- Pool the two main models and the main languages unless the table says otherwise.
- Apply Holm correction over these 21 tests, at family-wise 0.05.
- Everything else is descriptive, with CIs.

**Verdicts:**
- **Supported:** the stated direction holds, with the 95% CI excluding the null.
- **Refuted:** the CI excludes an effect in the stated direction, or falls outside the stated equivalence band.
- **Unclear:** anything else.

| ID | Hypothesis | Primary statistic | Supported if |
|---|---|---|---|
| H1 | Found but not said: the fact is found, and the last step fails | Share of T1's F3 failures classified "found" (M2) | CI lower bound > 50% |
| H2 | Learned the word, not the thing | Fact-specific pull: ΔLPI(taught) − ΔLPI(native), T1 vs parent, on items whose labels differ (§3 L) | CI below 0 |
| H3 | Spelling decides transfer | Transfer-model odds ratio for same string / token Jaccard | CI above 1 |
| H4 | Fine-tuning stores new facts near the output | M8: smallest k (fraction of depth) keeping 90% of EN accuracy, for T1 | point ≥ 0.5 and CI lower bound > 0.33 |
| H5 | English is the inner language, so transfer runs one way | Teacher-normalised: (T3: EN ÷ RU) − (T1: RU ÷ EN). ZH and HI are secondary | CI above 0 |
| H6 | Script matters beyond language | T5: ur share of hi (teacher-normalised). Also T4: zh-Hant share of zh | ur share's CI upper bound < 0.8. Refuted if CI lower bound > 0.9 |
| H7 | Multilingual distillation moves the fact into the shared space | Concept alignment at the bridge-peak layer (M4), T7 − T1 | CI above 0 |
| H8 | Fine-tuning edits English-output neurons | T1 ΔW share on EN-specific LAPE neurons ÷ random-set share | CI above 1 |
| H9 | Training format matters | T14 − T1, non-EN F3 (Qwen) | CI excludes 0 |
| H10 | Size narrows the gap | T1 relative gap (EN − non-EN) ÷ EN, 1.5B minus 14B | CI above 0 |
| H11 | Facts known naturally in one language look like taught facts | Found share among failures, ECLeKTic minus taught (T1) | CI inside ±10 points (equivalence) |
| H12 | The inner language follows the pretraining mix | G3: middle-third ZH probability, Qwen − Llama, tasks without EN or ZH | CI above 0 |
| H13 | You can't say what you can't translate | Transfer-model odds ratio for base translatability (G5c) | CI above 1 |
| H14 | The model's language map mirrors the family tree | Mantel r: model distance at the bridge peak vs lang2vec genetic distance, per main model | r > 0, p < 0.05 after Holm |
| H15 | A language direction switches a found fact into the right language | M9 rescue rate of Say failures, minus the random-direction control | CI above 0 |
| H16 | Fragmentation hurts transfer | Transfer-model odds ratio for target token count | CI below 1 |
| H17 | Bridge width predicts transfer | Spearman ρ over (language × model) points: bridge width vs T1 teacher-normalised ℓ accuracy | CI above 0 (bootstrap over languages) |
| H18 | The English shortcut overtakes the concept during training | M10: maximum non-EN effect share minus final, for T1 | point ≥ 3 points and CI above 0 |
| H19 | A new name has no multilingual home | Anchoring difference-in-differences (T12) | CI above 0 |
| H20 | Two barriers, reading and saying | Reading gap = teacher-normalised EN − ℓ on year items. Saying gap = the extra gap on word answers. Both for T1 | both CIs above 0 |
| H21 | Recognition survives where recall fails ("tip of the tongue") | Recognition-minus-recall index (§4), T1 | CI above 0 |

**Transfer model**
- Per model, item-level logistic regression on T1. The outcome is F3 correct (paired), per item × language.
- Predictors (standardised):
  - answer class;
  - same string as EN;
  - token Jaccard;
  - target token count;
  - base translatability (G5c);
  - name convergence at the bridge peak (G5d);
  - bridge width (G1);
  - same script as EN;
  - Indo-European;
  - parent LPI.
- Use standard errors clustered by entity.
- Report odds ratios with CIs, and the deviance explained by the item-level block vs the language-level block.

**Two-barrier decomposition (H20)**
- Per language and arm (T1, T6, T7):
  - reading gap: from year items, whose answers are identical in every language;
  - saying gap: the extra gap on proper-noun and common-noun items.
- Report it in accuracy and in effect share.

## 10. Code first (on the laptop, with parallel subagents; CPU tests on a tiny model)
Reuse the Phase 1 repo (inner branch `xl-v2`). Create branch `study-v4`.

**Required tests**
- The scorer reproduces a saved Phase 1 number exactly.
- Prefix-cached scoring matches full scoring within 2e-4.
- Entity token ids are identical across languages for patching; mismatches are listed and those items skipped.
- Patching with identical source and target leaves the outputs unchanged.
- Pool-restricted logit lens matches a brute-force computation.
- Generation judge v2 has unit cases per language: inflections, apostrophes, digit systems, 年.
- ICU transliteration and OpenCC conversion are deterministic.
- LDA, CKA and Mantel functions match reference values on toy data.
- The anchoring texts contain no value label, in any language.
- The shown-options orders are balanced.
- Bootstrap results reproduce with the same seed.
- The budget tracker stops a VM at its cap.

**Before launch, on the laptop:**
- fetch the Wikidata labels and aliases;
- run the OpenCC conversion;
- install lang2vec and run a code-mapping check (log any missing language).

## 11. VM plan, order and budget
**Asset step.** VM `breadth` first builds the NLLB assets (≤ 20 minutes):
- templates, frames and anchoring texts for tr, ur and as;
- it pushes them to branch `study-v4`.

All other VMs start with Part G (FLORES only) and with English-only training. They pull the assets before their
first non-English evaluation.

**Rule:** analyses run on the VM where their arm was trained. G4 is recomputed wherever M6 needs it.

| VM | Model | Jobs, in order | Cap (min) | Est. H200-h |
|---|---|---|---|---|
| q7-core | Qwen-7B | G1–G6 → LAPE neuron sets (push) → T1 → T7 → T6 → T3 → Full battery for parent, teacher, T1, T3, T6, T7 → M1–M10 for these → Lu vectors and Wang shortcut on T1 → ECLeKTic | 170 | 2.8 |
| q7-abl | Qwen-7B | G4 → T4, T5 → T12a, T12b → T9a–c → T8 → T10, T11 → T13, T14, T19 → batteries (Full for T4, T5, T12a, T12b; Core for the rest) → pull LAPE sets → M1, M2, M6, M7 overlap and M8 for its arms (§7 scope) | 170 | 2.8 |
| l8-core | Llama-8B | as q7-core | 160 | 2.6 |
| l8-abl | Llama-8B | as q7-abl, without T13, T14 and T19 → C2 and C3 training arms for Llama | 160 | 2.6 |
| c-edit | Qwen-7B, then Llama-8B, then the base models | MEMIT and AlphaEdit: covariance → C1 (P1+P2 × A/B) → C2 → C3 → M6 and M7 overlap for both editors → C2 and C3 training arms for Qwen → self-translate on both → second-seed T1 and T7 (Qwen-7B) → base models: G1, G3, then T1-base (Qwen) | 175 | 2.8 |
| breadth | NLLB, Gemma, Qwen-14B, Qwen-1.5B | assets → Gemma (G1–G5; LAPE sets; T1, T6, T7; batteries; M1, M2, M6, M7 overlap) → Qwen-14B (G1–G3; LAPE sets; T1, T7; batteries; M1, M2, M6, M7 overlap) → Qwen-1.5B (G1, G2; T1, T7; Core; M6) | 175 | 2.8 |
| **Total** | | | **1,010** | **16.4** |

**Expected time:** about 3–4 hours of coding on the laptop, then about 3 hours of wall-clock on the GPUs.

**Timing rule**
1. The first trained job on q7-core is T1 on P1-A with the Core battery. Write its minutes to `BUDGET.md`.
2. Re-project every VM from that number.
3. If the projected total exceeds 17 H200-h, apply the cut list in order until it fits, and log each cut.

**Cut list** (only if needed, in this order):
1. Tier 2 (never start).
2. Qwen-1.5B: reuse existing adapters only, no retraining.
3. T19 (long FT-EN), then T1-base (keep the base models' G1 and G3).
4. M5 attention knockout.
5. G3 on Qwen-14B.
6. The P2 states of T8, T10 and T11 (keep P1 × A/B).
7. A-EN's Full battery, reduced to F3, F4 and F9.
8. C3 on Llama.

**Never cut:**
- T1, T3, T4, T5, T6, T7, T9a–c, T12a and T12b, and the second-seed T1 and T7;
- the Full battery for parent, teacher, T1 and T7;
- G1–G4;
- M1, M2, M4, M6, M7 (overlap matrix), M8 and M10;
- C2 on both main models.

## 12. Outputs and end
**Files**
- `results.json`: every number, with its CI.
  - Every accuracy table is also broken down per relation (6 relations) and per answer class.
  - The seed-to-seed difference is reported alongside every method difference.
- `reports/release/`, for the paper's reproducibility (no weights):
  - the data generator with its seeds;
  - templates and frames in every language, with chrF scores;
  - Wikidata labels and QIDs;
  - the judge v2 code;
  - LAPE neuron index lists;
  - a README.
- `reports/FOUND_BUT_NOT_SAID_REPORT.md`:
  - plain words, with before → after numbers;
  - a verdict per hypothesis;
  - the per-language tables;
  - the language-coverage table;
  - the cut list as applied.
- The paper skeleton in the ACL template, with numbers via macros from `results.json`. Structure: project file §9.
- `DECISIONS_LOG.md` and `BUDGET.md` (billed minutes per VM and job).

**Figures**

| # | Figure |
|---|---|
| 1 | The recognition-to-recall ladder per language (F1–F9) for native facts, T1 and T7 |
| 2 | Read / Find / Say shares per language × arm, with native facts |
| 3 | Conversion curves: EN form vs target form per layer, native vs taught |
| 4 | Meaning vs language per layer per language, with each language's bridge shaded |
| 5 | The language map: trees at three layers, Mantel statistics, the natural-experiment pairs highlighted |
| 6 | Inner language: EN, ZH and target mass per layer, for Qwen, Llama and Gemma |
| 7 | The transfer matrix (train language × test language), both main models |
| 8 | Training dynamics: effect share per language, EN accuracy, Say share, ΔW norm per band |
| 9 | Weight space: ΔW norm per relative depth for every training language, method and model; neuron-level change maps; delta-logit-lens shares; language-subspace energy; principal angles |
| 10 | Anchoring difference-in-differences |
| 11 | Two barriers by answer class |
| 12 | Scatters: bridge width vs transfer (language × model); translatability vs effect share (item) |
| 13 | Depth: trained bands (T9) and post-hoc depth curves (M8) |
| 14 | Language neurons: the arm × language-neuron overlap matrix (training languages, methods, models), and the deactivation effects (T1 with EN neurons off, T3 with RU neurons off) |
| 15 | Benchmarks (C2, C3) with all baselines |
| 16 | Robustness: scale (1.5B / 7B / 14B) and family (Gemma) |

**Copy and shut down**
- Commit and push both repos.
- Copy at most 250 MB, with sha256.
- If a copy fails twice, PAUSE that VM and say so.
- Otherwise delete only your VMs and confirm their billing has stopped.

**Final message**
- one line per hypothesis H1–H21: the verdict and its number;
- the three most surprising findings, in plain words;
- billed hours per VM and in total;
- VM status and the copied files.

## 13. Part S: the solution (ON HOLD)
The owner decides the solution after this study, with a separate 5 H200-hours. Do not start any solution run.

The report must end with a "solution evidence" table:
- Read / Find / Say shares, T1 vs T7;
- which band transfers best (T9);
- the anchoring effect (T12);
- whether transfer peaks early in training (M10);
- the language-subspace energy of T1 vs T7 (M6);
- which languages T7 leaves behind (held-out vs seen).
