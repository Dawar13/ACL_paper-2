# Lu et al. (EMNLP 2025) and Wang et al. (ACL 2025): methods to implement

Implementation brief for agent E. Target models: Qwen2.5-7B-Instruct (28 blocks, d=3584, untied embeddings) and Llama-3.1-8B-Instruct (32 blocks, d=4096, untied). Convention used throughout: `hs[k]` = `output_hidden_states[k]`, so the output of block l is `hs[l+1]` and the input of block l is `hs[l]`. Anything marked **Our choice** is not from the papers or code.

Sources read: arXiv HTML v2 of both papers, the ACL Anthology PDFs (2025.emnlp-main.762, 2025.acl-long.253) and the released code at the commits pinned below. Appendix letters differ between Lu arXiv v2 and the EMNLP version; EMNLP numbering is used unless stated.

---

## 1. Lu, Zhang, Eickhoff, Pavlick. "Paths Not Taken: Understanding and Mending the Multilingual Factual Recall Pipeline" (EMNLP 2025, pp. 15066-15096; arXiv 2505.20546)

**Code:** https://github.com/mlu108/paths_not_taken, pinned at `0318194d41e8175c134a7fd83394b328bec11544` (abbreviated `PNT` below; files are `demo_intervention_performance.py` = `DIP`, `demo_load_datasets_model.py` = `DLD`, `prepare_ICL_fv.py`, `demo_helpers.py`). Data ships in `knowLLM_DATASETS/`. The loader `DLD#L334-L388` has a hard-coded Hugging Face login token at L337: do not reuse it.

**Setting.** Main model Llama-3.2-3B (base, 28 blocks, tied embeddings), run through TransformerLens in fp32 with `fold_ln=False` (`DLD#L365`). Appendix I.2 repeats on Qwen2.5-3B (base). Own dataset: 2,862 manually validated parallel triples, 10 relations (`animal_classification, book_language, country_currency, country_language, country_religion, language_family, musician_country, musician_instruments, object_color, person_university`), 6 languages (en, zh, ja, ko, fr, es), zero-shot completion prompts such as "The main religion practiced in United States is". Split 40/10/50 train/val/test (EMNLP fn. 5: 962/287/1495), done per relation and language **grouped by answer value**, so test answers never occur in train (`DIP#L132-L184`). Appendix I.1 also evaluates on KLAR.

### 1(a) Error split: "not found" vs "found but not converted"

> "As shown in Figure 2 (middle), for the first type, in 21.7% of the error cases, the model successfully produces intermediate English answers around layer 21 but the target-specific answer never becomes a top-ranked prediction. The second case is the remaining 78.3% instances (right), where the model is unable to retrieve the correct English answer therefore neither English or the target-language answer is top-ranked." (§2)

> "we analyze failure cases by checking whether the model correctly identifies the intermediate English answer at layer 21. Due to tokenization, we consider the predicted token correct if it either appears within the correct answer string or if the correct answer is contained within the predicted token. If the model's top-1 prediction at that layer matches the correct English answer, we categorize it as agnostic correct." (App. C.2; B.1 in arXiv v2)

> "Following Nostalgebraist (2020), We project the hidden state after each layer FFN's operations to vocabulary logits with the frozen un-embedding matrix then apply a soft-max function" (App. C.1)

- Method: logit lens only (activation patching is used separately for component attribution, App. D.2: AIE over attention vs MLP in layers 22-25). Position: last prompt token. Layer: block 21 of 28 (also tabulated for 20 to 27). Criterion: top-1 decoded token matches the **English** answer. Split = {agnostic correct, agnostic incorrect} x {final correct, final incorrect}; "found but not converted" = agnostic correct and final incorrect. EMNLP Table 6 (layer 21, n=2385): final-incorrect and agnostic-correct 407 (17.06%), final-incorrect and agnostic-incorrect 1470 (61.64%), i.e. 21.7% / 78.3% of errors.
- Code: `demo_helpers.py#L778-L819` reads precomputed top-k files and calls `check_matching(pred, english_attribute)`; the script that writes those top-k files is **not released**. The in-loop version `DIP#L582-L592` computes `resid_post[L] @ W_E.T` with **no final norm** and uses `W_E.T` (valid only because Llama-3.2-3B ties embeddings). Matching `DIP#L595-L609`: spaCy-lemmatised `difflib` ratio >= 0.6, else substring either way.

### 1(b) Recall task vector

> "Using all training instances with 5-shot ICL examples, we compute the average hidden activation $\bar{h}^{\ell}$ at the final token position, extracted at a specific layer $\ell$. We inject this averaged vector into the model's residual stream at layer $\ell$ and then evaluate the test set. [...] this vector is extracted and applied for samples across different tasks (different relation-datasets and languages)" (§4.2)

> "we extract the candidate vector from the residual stream at the output of layer $\ell$ and apply the intervention at the beginning of the same layer during inference. Figure 17 shows that the best combination is layer 3 with a scaling factor of 2." (App. E.5)

> "we test vector injection at each layer from 0 to 5, with scales ranging from 1 to 5 in increments of 1." (App. E.6.2)

- Prompts: 5-shot ICL in all 6 languages (English included) and all 10 relations, pooled into one vector. Format (`prepare_ICL_fv.py#L20-L27`, `#L95-L101`): `instruction + "Q: x1\nA: y1\n\n...Q: x\nA:"`, instruction per relation and language from `DLD#L140-L220` (e.g. "What is the main religion in each country?"), concatenated with no separator. Demonstrations and the query are drawn at random from the **whole** relation file (`prepare_ICL_fv.py#L63-L90`, seed 0), and the `known_id` used for the train filter is the row index, not the query (`DLD#L255-L267`), so the "train-only" filter does not actually exclude val/test facts.
- Computation (`DIP#L732-L771`): plain mean of `resid_post[ℓ][0,-1]` (= `hs[ℓ+1][-1]`), cast to fp32. No difference, no normalisation.
- Application (`DIP#L641-L644`, `#L239-L248`): add `scale * r` to `resid_pre[ℓ]` (= input of block ℓ, `hs[ℓ]`) at position -1 only.
- Selection (§4.3): validation gain in intermediate English answer correctness (Figure 17 plots final accuracy).

### 1(c) Translation difference vector

> "for each layer $\ell\in\mathcal{L}$ where $\mathcal{L}=\{21,22,23,24,25,26,27\}$, we first compute the mean activation $\bar{h}_{\mathcal{C}}^{(\ell)}$ for all fact-recall prompts $p_{\mathcal{C}}\in\mathcal{C}$ and $\bar{h}_{\mathcal{T}}^{(\ell)}$ for all translation prompts $p_{\mathcal{T}}\in\mathcal{T}$:
> $\bar{h}_{\mathcal{C}}^{(\ell)}=\frac{1}{|\mathcal{C}|}\sum_{p_{\mathcal{C}}\in\mathcal{C}}h_{p_{\mathcal{C}}}^{(\ell)}\qquad\bar{h}_{\mathcal{T}}^{(\ell)}=\frac{1}{|\mathcal{T}|}\sum_{p_{\mathcal{T}}\in\mathcal{T}}h_{p_{\mathcal{T}}}^{(\ell)}$ (1)
> We define the translation difference vector at layer $\ell$ as $\Delta^{(\ell)}=\bar{h}_{\mathcal{T}}^{(\ell)}-\bar{h}_{\mathcal{C}}^{(\ell)}$. To intervene, we add $\Delta^{(\ell)}$ to the residual stream of a multilingual fact-recall input at layer $\ell$ at the final token position." Footnote: "The intervention is computed using the residual stream value before layer processing and reinserted at the same point." (§3.2)

> "we find that intervening at layer 21 yields the largest improvement in this stage's average performance" (§3.3)

- Translation prompts T: English answer into target language, from `knowLLM_DATASETS/translation/<rel>/from_english_to_<lang>.json`, e.g. `Translate a word from English to japanese. Word: 'Christianity'. Translated: '` (the paper's example wording differs). Only zh, ja, ko, fr, es (`DIP#L697-L704`). Fact-recall prompts C: zero-shot prompts in all 6 languages incl. English (`DIP#L705-L714`). Train split only.
- Computation: `resid_pre[ℓ][0,-1]` (= `hs[ℓ][-1]`) averaged (`DIP#L251-L312`, read at L299); Δ = mean_T - mean_C (`DIP#L720`). Pooled over languages; language-specific vectors "comparable" (fn. 2).
- Application: Δ added **unscaled** to `resid_pre[ℓ]` at position -1 (`DIP#L645-L649`).
- In the combined condition, mean_C is computed **with the recall vector active**, but hooked at `resid_post[H]` (`DIP#L290-L296`) rather than `resid_pre[H]` as at evaluation. Unexplained inconsistency.

### 1(d) Hyperparameters, evaluation, headline results

> "We perform a grid search over translation difference vectors applied at layers 21 to 26 and recall task vectors from layers 1 to 4, each scaled by factors ranging from 1 to 4 [...] applying the translation vector at layer 25 and the recall vector at layer 3, both with a scaling factor of 2, yields the highest validation final accuracy." (App. F)

| Setting (Llama-3.2-3B, 28 blocks) | Translation Δ | Recall r |
|---|---|---|
| Single interventions | block 21, scale 1 | block 3, scale 2 |
| Combined (paper) | block 25, scale "2" (text) | block 3, scale 2 |
| Released script as run | block 25, scale 1 (no scaling in code) | **block 2, scale 3** |

The script parses `--diff_layer/--task_layer/--task_scale/--seed` but then hard-codes `DIFF_LAYER=25, H_VECTOR_LAYER=2, H_VECTOR_SCALE=3, RANDOM_SEED=15` (`DIP#L798-L819`), so the README command does not run the paper's configuration. Qwen2.5-3B layers and scales are only in figures, not text.

- Generation (`DIP#L612-L691`): greedy, `len(tokenizer(answer)) + 2` new tokens (HF count includes BOS), full recomputation each step with **no KV cache**; hooks re-add the vectors at the current last position on every step. Correct if the NFKC-lowercased continuation starts with the gold answer (`DIP#L532-L545`).
- Results (EMNLP Tables 14/17, test, non-English mean accuracy): original 20.07, translation only 31.50, recall only 39.37, combined 41.22; zh 2.39 to 41.83, ja 6.45 to 33.87, ko 10.48 to 29.03, fr 46.40 to 48.40, es 36.16 to 52.80, en 61.29 to 63.71. Conversion correctness 39.56% to 67.74% with Δ (§3.3). Claimed: "up to 37.6 percentage points in the lowest-performing language and [...] an average gain of 19.04 points" (§1). KLAR (App. I.1): improves 11 of 12 languages, ja +36.5, zh +29.5.

### Implementation notes for our setting (Lu)

1. **Index mapping.** Their `resid_pre[ℓ]` = our `hs[ℓ]` (input of block ℓ); their `resid_post[ℓ]` = our `hs[ℓ+1]`. Inject into input of block ℓ with a `register_forward_pre_hook(..., with_kwargs=True)` on `model.model.layers[ℓ]` (handle `hidden_states` arriving positionally or as kwarg) or a forward hook on `layers[ℓ-1]` (handle tuple and tensor outputs across transformers versions). Add at position -1 only.
2. **Recall vector:** r = mean over train 5-shot prompts of `hs[ℓ_r+1][-1]`; add `i * r` to `hs[ℓ_r]` at the last token. **Our choice:** grid ℓ_r in {0..5}, i in {1..5} on val; start at ℓ_r=3, i=2 for both models (early absolute layer, as in the paper). Log `||i r|| / ||hs[ℓ_r][-1]||`, since adding a scaled mean (not a difference) is a large perturbation; Qwen's early-layer outlier dimensions make this worth checking.
3. **Translation vector:** Δ = mean_T `hs[ℓ_t][-1]` - mean_C `hs[ℓ_t][-1]`, added unscaled. **Our choice:** grid ℓ_t over roughly 0.70N to N-1 (Llama-3.1-8B: 22 to 31; Qwen2.5-7B: 19 to 27), scales {1, 2}; starting points by relative depth: single 21/28 maps to Llama 24, Qwen 21; combined 25/28 maps to Llama 28, Qwen 25. In the combined condition compute mean_C with r applied exactly as at evaluation (input of block ℓ_r), not the code's `resid_post` variant.
4. **Error split:** **Our choice:** use the standard logit lens (final RMSNorm then `lm_head`, which is required since both our models are untied), top-1 at the last prompt token, at the layer where English-answer rank peaks on correct cases (relative 21/28 gives Llama about 24, Qwen 21), sweeping 0.7N to N-1 as they did for 20 to 27. Keep their match rule (lemmatised ratio >= 0.6 or substring) for comparability.
5. **Decoding:** run with `use_cache=False` and re-add vectors at position -1 each step to match their behaviour; with KV cache the steered prompt token would persist in the cache, which they never do.
6. **Prompts:** they used a base model with raw completion. **Our choice:** use the same prompt format (chat template or not) for extraction and evaluation, with "last token" being the final prompt token of that format. Fix the ICL leakage by building demonstrations from train facts only, and split by answer value as they did.

---

## 2. Wang, Adel, Lange, Liu, Nie, Strötgen, Schütze. "Lost in Multilinguality: Dissecting Cross-lingual Factual Inconsistency in Transformer Language Models" (ACL 2025, pp. 5075-5094; arXiv 2504.04264)

**Code:** https://github.com/cisnlp/KLAR-CLC pinned at `be0c9abb484086dfa6c7ccbf80f80f0236fa129b` (abbreviated `CIS`). **Data:** https://github.com/boschresearch/KLAR-CLC pinned at `02f73c57ea17d4fd9f8b08fd55547058a601ba52` (`klar/<lang>/<relation>.json`, CC-BY-4.0; the paper's footnote points here, but this repo only holds data plus `filter_knowns.py`). The shortcut builds on https://github.com/evandez/relations pinned at `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07` (`REL`). **Not released:** the modified `src/operators_shortcut.py` and modified `src/functional.py` (the driver calls `make_prompt(..., n_icl_examples, no_entity_space, language)`, which the upstream signature lacks) and `klar_filtered_indices/en/*.json`.

**Setting.** LLaMA2-7B (base) and BLOOM-560M. KLAR: 2,619 parallel triples, 17 languages, 20 relations, template "<Question> The answer is:" (5 templates per relation; code uses `prompt_templates[0]`), 3-shot ICL (`CIS run_scripts/save_hidden_states.sh`, `shortcut_relations.py` `--n_icl_examples 3`). 12 languages for LLaMA2: ca, en, es, fr, hu, ja, ko, nl, ru, uk, vi, zh.

### 2(a) Language-transition analysis (logit lens)

> "we use Logit Lens Nostalgebraist (2020) to project latent states at each layer to the vocabulary (unembedding) and measure the rank (the lower, the better) of the target object at each layer. Specifically, we compare the rank of the correct object in its target language (rank_target_correct) and its English equivalent (rank_en_correct)." (§5.1)

> "This phase continues until layer 28 in LLaMA2 and layer 19 in BLOOM, where a notable divergence occurs. The English rank (rank_en_correct) begins to increase, while the target-language rank (rank_target_correct) continues to decrease." (§5.1)

Code: block output (`hook_resid_post`) at the token before the object span, **with final norm** (`normalize_before_unembedding: true`, `CIS llm-transparency-tool-bak/config/backend_llama-2-7b.json`; `server/app-backend.py#L352-L358`); rank by argsort (`#L415-L436`); rank of the **first token** of target and English objects (`#L1240-L1258`). For errors (§6, Fig. 5) they also track the rank of the model's final wrong answer. Also: last-token cosine similarity across languages (§5.2) and fastText language ID of top-10 logit-lens tokens (§5.4).

### 2(b) The linear shortcut

> "we hypothesize that the mapping from the model's latent state at layer $n$ to the final layer $N$, i.e., $h_{n}\rightarrow h_{N}$ can be well-approximated by a linear function $f(h_{n})=Wh_{n}+b\approx h_{N}$. Using $m$ correctly predicted samples per relation, we estimate $W$ and $b$ via first-order approximation [...] We optimize one linear shortcut per language, shared across all relations [...] At inference time, the learned shortcut $f(\cdot)$ is applied to bypass the original final-layer computations" (§7.1 and fn. 11)

> "we use first-order approximation to estimate $W_{r}$ and $b_{r}$ as the mean Jacobian and bias across $m$ correctly predicted factual samples $\{h_{n_{i}},h_{N_{i}}\}_{i=1,\dots,m}$:
> $W_{r}=\mathbb{E}\left[\frac{\partial F}{\partial h_{n}}\Big|_{(h_{n_{i}},h_{N_{i}})}\right],\quad b_{r}=\mathbb{E}\left[h_{N}-\frac{\partial F}{\partial h_{n}}\Big|_{(h_{n_{i}},h_{N_{i}})}h_{n}\right]$ (1)
> [...] a scalar constant $\beta$ is introduced as a hyperparameter and multiplied by $W_{r}$ as a corrective factor: $f(h_{n})=\beta W_{r}h_{n}+b_{r}=Wh_{n}+b$ (2)" (App. A.3.1)

- **What is fitted:** not least squares and not ridge. W is the mean of per-sample Jacobians (autograd), b the mean of `z_i - J_i h_i`; β rescales only W. No regularisation.
- **Fitting data:** samples the model already answers correctly under the 3-shot prompt (top-1 first token is a non-trivial prefix of the object, `REL src/functional.py#L670-L674`); `m = min(0.75 x n_correct, 25)` per relation (`CIS utils_scripts/shortcut_relations.py#L106-L126`).
- **Positions and layers (from code):** h = output of block n at the **last prompt token** (`shortcut_last_token=True`, `shortcut_relations.py#L205-L216`); z = output of the **last block**, before the final norm (`REL src/functional.py#L60-L174`, Jacobian and bias at L154-L155). Upstream indexing (`REL src/models.py#L185-L200`: integer layer = output of `model.layers.{n}`) means LLaMA2 n=30 bypasses **only block 31**, and BLOOM n=21 bypasses blocks 22 and 23. This assumes the unreleased `operators_shortcut.py` keeps upstream indexing.
- **Inference:** `z = beta * (W @ h) + b`, then `lm_head = Sequential(final_norm, lm_head)` (`REL src/operators.py#L93-L105`, `src/models.py#L43-L55`). Next-token only; no multi-token decoding through the shortcut is defined.
- **Granularity conflict:** the paper says one shortcut per language shared across relations; the released driver fits one operator **per (language, relation)** on that relation's train samples (`shortcut_relations.py#L75-L82`, `#L175-L186`). Also unclear: whether the Jacobian prompts use 3 demonstrations or all other train samples (upstream `JacobianIclMeanEstimator`, `REL src/operators.py#L211-L284`, uses all other train samples).

### 2(c) Hyperparameters, metrics, results

> "For the layer $n$, we search within the range of $[20,32]$ for LLaMA2 and $[12,24]$ for BLOOM. The scalar constant $\beta$ is searched over the range $[0,5.0]$ in increments of 0.25 [...] The number of samples $m$ is selected from $[10,25,40,50]$. The hyperparameter search is conducted for each language individually." (App. A.3.2)

- Chosen: n=30 (LLaMA2), n=21 (BLOOM), m=25, β per language. LLaMA2 (Table 5): ca 4.75, en 1.50, es 3.00, fr 4.25, hu 2.50, ja 2.25, ko 4.50, nl 3.50, ru 4.25, uk 2.25, vi 1.00, zh 1.50. BLOOM (Table 6): ar 1.25, ca 1.00, en 1.25, es 1.00, fr 0.75, vi 1.25, zh 1.50. Selection maximises accuracy, and no separate dev set is described.
- Metrics: accuracy; cross-lingual consistency (CLC) vs English = |correct_en ∩ correct_L| / |correct_en ∪ correct_L| (`shortcut_relations.py#L159-L161`, `#L315-L319`). The paper says §4 accuracy is judged on the full answer (`boschresearch filter_knowns.py`: 3-shot, greedy, 10 new tokens), but shortcut accuracy in code is the first-token prefix check over **all** samples of the relation, including the 25 fitting samples (`shortcut_relations.py#L241-L296`).
- Results (Table 2, mean accuracy over languages): LLaMA2 71.47 to 76.08 (Table 7: +4.60); BLOOM 43.24 to 51.67. Baselines: Google-translate round trip 53.88 / 28.03, early-exit translation 13.93 / 15.68, fine-tuning 72.26 / 31.73. LLaMA2 average CLC goes from 70.44 to 75.52 (+5.07), with per-relation gains of +2.18 to +9.75 (Table 7).

### Implementation notes for our setting (Wang)

1. **Index mapping:** h = `hs[n+1][-1]` (output of block n). z must be the **pre-norm** output of block N-1, taken with a forward hook on `model.model.layers[-1]`. Do not use `hs[N]`: in HF it already has the final norm applied.
2. **Jacobian:** run the prefix with KV cache, then the last token alone with a hook that replaces block n's output at that token by a free variable; J = d z / d h through blocks n+1..N-1 only (`torch.func.jacrev` or `torch.autograd.functional.jacobian`). Average J and `z - J h` incrementally (J is 4096^2 or 3584^2). **Our choice:** fp32 for the bypassed blocks (Wang used fp16, `shortcut_relations.py#L69`).
3. **Apply:** a forward hook on `layers[n]` stores `out[:, -1]`; a forward hook on `layers[N-1]` replaces `out[:, -1]` with `beta * W h + b`; the model's own final norm and `lm_head` follow. This is KV-cache safe because nothing reads the last block's output except the head.
4. **Defaults, our choice:** depth-matched n = N-2 (Llama-3.1-8B n=30; Qwen2.5-7B n=26), search n over 20..30 (Llama) and 17..26 (Qwen) (n = N-1 is the identity). β grid 0 to 5 in steps of 0.25 and m in {10, 25, 40, 50}, tuned per language on a **held-out dev split** (unlike the paper). Primary granularity per language pooled over relations (paper text); per-(language, relation) as the code-faithful ablation.
5. **Decoding and metrics, our choice:** report their first-token prefix metric for comparability, and also full-answer accuracy by applying the hook at every greedy step. Fit only on train facts and evaluate on disjoint test facts. Report CLC as intersection over union with English.
6. **Logit lens:** final norm then `lm_head` on `hs[l+1][-1]`, ranks of the first tokens of target and English objects, as in their code.
