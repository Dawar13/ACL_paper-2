# Chua et al. (COLM 2025) mixed-language fine-tuning: recipe for T11

Sources read: arXiv v2 (4 Mar 2025, 26 pp; HTML anchors `P#...` = https://arxiv.org/html/2406.16135v2), repo at commit `62d79fe` (`R` = https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251), the TOFU trainer it points to (`T` = https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e), and the released checkpoints on HF (`cross-ling-know/*`). The COLM camera-ready (OpenReview `AwRFhS5grK`, 31 pp in the proceedings) sits behind OpenReview's bot challenge and could not be read. **The repo releases no mixing or training code and no mixed data: only eval code, a config, and checkpoints.**

## 1. Mixing data

- **Corpus.** WikiText-2 (main HP-Quiz experiment) and WikiText-103 (MMLU experiment), plus an in-domain HP subset of WikiText-103 ([P#S4.SS2](https://arxiv.org/html/2406.16135v2#S4.SS2)): `general knowledge where we use WikiText-2 or WikiText-103 ... and domain-specific where we use a subset of WikiText-103 that is highly related to Harry Potter`. A "document" is one non-empty line of the HF `wikitext-103-v1` train text: `documents = content.split('\n')`, giving `1165029` documents ([R/HP/Wiki103-HP/read_index_for_wikitext-103.ipynb?plain=1#L31-L37](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/HP/Wiki103-HP/read_index_for_wikitext-103.ipynb?plain=1#L31-L37)).
- **Amount.** WikiText-2: `one epoch` ([P#A4.SS2](https://arxiv.org/html/2406.16135v2#A4.SS2)). All released WikiText-2 checkpoints are `checkpoint-115` for both Llama2 and Llama3, i.e. about 115 x 32 = 3.7k examples (my inference; the paper gives no count). WikiText-103: `200 steps` (Llama3-8B) or `400 steps` (Llama2-7B) at batch 32, so 6,400 or 12,800 examples out of 1.17M. Which documents were drawn is not stated. HP subset: `4,348 documents (0.37% of WikiText-103)` ([P#A4.SS3](https://arxiv.org/html/2406.16135v2#A4.SS3)). The repo's index file has 4,358.
- **Languages.** `the target language is always randomly chosen uniformly from {en, fr, de, es, it}`, so each unit has P(non-English) = 0.8. Do not confuse this with the separate embedding probe in §2.2, which uses p = 0.2 per word (`each word has a p=0.16 probability of being translated into a non-English language`).
- **MT.** §4.2 only says `the translation tool`. Google Translate is named for every other translation in the paper (`We perform translation via the Google Translate API`, §3.1/§2.2). The repo uses the unofficial client `from googletrans import Translator` ([R/MMLU/translate.py#L19-L22](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/MMLU/translate.py#L19-L22)), pinned to `googletrans==4.0.0-rc1` ([R/install.sh#L18](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/install.sh#L18)).
- **Mixing units** ([P#S4.SS2](https://arxiv.org/html/2406.16135v2#S4.SS2)), quoted:
  > (1) Full document translation ... (2) Sentence-level translation: each document is split into units of sentences, using common English punctuation marks (Python regex `r'(\s*[\.,;!?]\s+)'`) ... (3) k-word chunk-level translation ... a "word" is any consecutive sequence of characters separated by ... `r'(\W+)'` ... splitting into sentence first, and then split each sentence into k-word chunks.

  The figure legends and checkpoint names (`sentence8words`) give **k = 8**. The paper says nothing about mixing ratios beyond this. Each unit appears in exactly one language: `this approach differs from using parallel corpora`. Note that the "sentence" regex also splits on commas, so the units are really clauses.
- **"Main" variant.** None is designated. Sentence-level is used for the embedding analysis and for in-domain HP (`especially at sentence-level`). On MMLU, `Word-level mixing slightly outperforms in 5-shot settings, while sentence-level mixing is more effective in 0-shot settings`. The best variant depends on the model: `Word-level ... most effective for Llama2-13B, whereas sentence-level ... for Mistral-7B`. For Llama3-8B, 8-word chunks give the best HP-Quiz results and the most consistent gains on unseen languages (Figs 7 and 8).

Pseudo-code (reconstructed from the text above; the authors' code is not released):
```python
LANGS = ["en","fr","de","es","it"]; rng = random.Random(42)
def mix(doc, unit="8words", k=8):
    if unit == "document": return mt(doc, rng.choice(LANGS))
    out = []
    for i, s in enumerate(re.split(r'(\s*[\.,;!?]\s+)', doc)):
        if i % 2 or not s.strip(): out.append(s); continue          # keep delimiter
        if unit == "sentence": units = [s]
        else:
            t = re.split(r'(\W+)', s)                                    # words at even indices
            units = ["".join(t[j:j+2*k]) for j in range(0, len(t), 2*k)]
        out += [u if (l := rng.choice(LANGS)) == "en" else mt(u, src="en", dest=l) for u in units]
    return "".join(out)
```

## 2. Hparams of the mixed-language FT stage

The paper says only: `learning rate of 2e-5 and a batch size of 32`, `AdamW`, `2 NVIDIA A100` GPUs, `6.1 seconds` per step for Llama3-8B ([P#A4.SS2](https://arxiv.org/html/2406.16135v2#A4.SS2)). The FT README says `We use this external codebase` (TOFU `finetune.py`) with the hparams in `ft_config.yaml` ([R/FT/README.md#L3-L5](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/FT/README.md#L3-L5)). That config is `LoRA: r: 0, alpha: 32, dropout: 0.05; batch_size: 2; gradient_accumulation_steps: 8; num_epochs: 1; lr: 2.0e-05; weight_decay: 0.01; seed: 42` ([R/FT/ft_config.yaml#L1-L10](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/FT/ft_config.yaml#L1-L10)).

| Item | Value | Source |
|---|---|---|
| FT type | **Full FT**: `r: 0` skips TOFU's `if cfg.LoRA.r != 0` branch. Released checkpoints are full shards, `torch_dtype: float32` | [T/finetune.py#L104-L113](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/finetune.py#L104-L113), [HF config](https://huggingface.co/cross-ling-know/llama3-8b-wiki103-mixed-lang-sentence8words/blob/526315ec1c5ea5b5da1631bef30edd3be486ba23/config.json) |
| Batch | 2 per GPU x 8 accumulation x 2 GPUs = `32` | config + paper |
| LR, optimiser | `2e-5`; `optim="paged_adamw_32bit"`, `weight_decay = 0.01` | [T/finetune.py#L73-L93](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/finetune.py#L73-L93) |
| Schedule | Not stated. TOFU sets `warmup_steps=max(1, max_steps//cfg.num_epochs)` with HF's default linear scheduler. With `num_epochs: 1`, warm-up spans the whole run, so the LR ramps 0 to 2e-5 and never decays (inference from the code) | [T/finetune.py#L78](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/finetune.py#L78) |
| Steps | WikiText-2 and HP docs: 1 epoch. WikiText-103: 200 (Llama3-8B), 400 (Llama2-7B) | paper D.2 |
| Precision, sequence length | `bf16=True`, DeepSpeed ZeRO-3 with no offload; `max_length = 500` (TOFU's QA loader; the raw-text loader is unreleased) | [T/finetune.py#L58-L60](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/finetune.py#L58-L60), [T/config/ds_config.json#L1-L12](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/config/ds_config.json#L1-L12) |
| Models | **Base** Llama2-7B and Llama3-8B (main); Llama2-13B and Mistral-7B (Fig 14). Qwen2.5-7B and Llama-3.1-8B are only evaluated off the shelf, never fine-tuned | paper, [R/MMLU/scripts/0shot/llama3-ft.sh#L16-L19](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/MMLU/scripts/0shot/llama3-ft.sh#L16-L19) |

## 3. The "then FT-EN" step, and evaluation

- **There is no sequential "mixed FT, then English knowledge FT" experiment anywhere in the paper.** Their designs are:
  - (a) Mixed FT of the base model on general WikiText, then testing knowledge the model already holds from pre-training (HP-Quiz, MMLU; `WikiText-2 has no overlap with Harry Potter characters or spells`).
  - (b) English-only FT on HP documents or on TOFU, run only to *show* the barrier (§3.2). The English HP FT uses `one epoch with the same set of hyperparameters`. For TOFU they report only `we use the original dataset for English fine-tuning`, with no hparams.
  - (c) Mixed FT on the in-domain HP documents *instead of* English FT (Fig 18).
  - No mixed-language fix is tried on TOFU, which is the setting closest to our synthetic facts.
- **HP-Quiz evaluation.** 300 MCQs (`157 about characters and 143 about magic spells`) in en, fr, de, it, es ([R/HP/README.md#L7](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/HP/README.md#L7)), plus 11 unreleased languages in v2 (ms, da, fi, no, bn, am, ru, zh, he, ar, hi). The prompt is a translated instruction followed by `{question}\nA. ...\nD. {choice_D}\nAnswer: ` ([R/HP/evaluate.py#L26-L32](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/HP/evaluate.py#L26-L32), [#L55-L68](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/HP/evaluate.py#L55-L68)). Scoring is accuracy, taking the argmax over the next-token logits of `A/B/C/D` ([#L71-L93](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/HP/evaluate.py#L71-L93)).
- **Other evaluations.** TOFU uses ROUGE against the English answer. MMLU uses the Hendrycks template, 0-shot and 5-shot. In "mixup" MMLU, the question and each of the four options get a distinct language via `random.shuffle(['en','fr','de','es','it'])` ([R/MMLU/translate.py#L118-L146](https://github.com/google-research/crosslingual-knowledge-barriers/blob/62d79fe53fa5c8d3284471654be5b5de7fd71251/MMLU/translate.py#L118-L146)).

## 4. Headline numbers

Table 3 ([P#S4.T3](https://arxiv.org/html/2406.16135v2#S4.T3)), 0-shot MMLU accuracy (%) after WikiText-103 FT:

| | Llama2-7B En | Llama2-7B Mixup | Llama3-8B En | Llama3-8B Mixup |
|---|---|---|---|---|
| Un-FTed | `41.53` | `32.18` | `60.54` | `48.62` |
| En FTed | `41.21` | `31.46` | `60.32` | `47.83` |
| Mixed (sentence) FTed | `42.05` | `34.08` | `60.45` | `51.75` |
| Mixed (words) FTed | `42.00` | `34.06` | `60.28` | `50.88` |

HP-Quiz results are given only as figures. These values are read off the plots by me (about +/-0.01):

- **Fig 7, Llama3-8B, WikiText-2 FT** (order: en-FT / document / sentence / 8 words):
  - en: 0.59 / 0.60 / 0.61 / 0.64
  - average of fr, de, es, it: 0.46 / 0.47 / 0.48 / 0.51
- **Fig 8, zero-shot languages** (en-FT vs 8 words): ru 0.44 vs 0.46, zh 0.39 vs 0.40, hi 0.37 vs 0.40. Sentence-level falls *below* en-FT on ru, zh, bn and am.
- **Fig 18, Llama2-7B in-domain HP**, average of the four non-English languages: en-FT 0.41, sentence 0.42, 8 words 0.40, parallel (5x data) 0.44.

The gains are a few points at most.

## 5. Ambiguities, gaps, and the T11 adaptation

**Not released or not stated:**
- The FT-data mixing and translation script, and the mixed corpora.
- Which WikiText-103 documents were sampled.
- The raw-text dataset class (truncation, packing, loss masking).
- The LR schedule, which is inferred only from TOFU code. TOFU's git history was rewritten on 2025-02-25, so the exact 2024 trainer cannot be recovered.
- The MT system for the FT data (Google Translate is the likely one).
- The extra HP-Quiz languages.
- The COLM camera-ready text. Values above are from arXiv v2.

**Not tested by them:** LoRA, instruct models, synthetic-fact knowledge, and any sequential "mix then FT-EN" order.

**Adaptation for T11 (ours, not their recipe):**
1. **Stage 1, data.** Take `wikitext-103-raw-v1` train, non-empty, non-heading lines. Draw 6,400 paragraphs with seed 42 (their Llama3-8B budget of 200 steps x 32). Mix with **8-word chunks inside sentences** (best for Llama3-8B and on zero-shot languages; run sentence-level as an ablation). Translate with Google Translate, using languages uniform over `{en, fr, de, es, it}`, unchanged. This keeps tr, ru, hi, zh and as zero-shot, matching their Fig 8 regime. de is in the mix, so report it separately. Expect roughly 2.5M characters to translate. Cache by chunk. WikiText cannot contain our invented facts; never put fact documents into stage 1.
2. **Stage 1, training.** Plain causal-LM loss on raw text with no chat template, one paragraph per example, truncated at 512 tokens, 200 optimiser steps at effective batch 32, AdamW with weight decay 0.01, bf16. Use LoRA r16/alpha32 on all linear layers with dropout 0.05 (TOFU's `find_all_linear_names`). Their 2e-5 is a full-FT LR, so raise it for LoRA (suggest 1e-4, 10% warm-up, linear decay). Then `merge_and_unload()` as TOFU does ([T/finetune.py#L128-L129](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/finetune.py#L128-L129)).
3. **Stage 2.** Our standard English facts FT, with a fresh LoRA and the same hparams as the FT-EN-only arm. Evaluate en, de, tr, ru, hi, zh and as as in the rest of the study.
4. **Required control.** Run "English WikiText (the same 6,400 paragraphs, untranslated, same steps), then FT-EN". This is their `En FTed` row, which on its own lowers scores in Table 3. Without it, any T11 effect cannot be attributed to mixing.
5. **Caveats to log:**
   - They used base models. Check that stage 1 does not degrade chat-format or English accuracy on the Instruct models.
   - Their knowledge was already in the weights *before* mixing, so the reverse order (FT-EN, then mixed FT) matches their setup more closely. It is worth a cheap ablation.
