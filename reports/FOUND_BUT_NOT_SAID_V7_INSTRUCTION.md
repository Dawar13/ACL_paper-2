# OWNER INSTRUCTION v7 (FINAL): the last 3 H200-hours, then the paper (1 Jan 2027)
This replaces v6 (the closeout instruction). v6's G1–G3 GPU jobs are cancelled; what is still needed from them is
below. Every v4.2 and v5 definition still holds. This is the last GPU work for this paper.

## Why this plan (from `DATA_FOR_METHOD_JAN1.md`)
The data points to one account of the failure: **saying a taught fact in language ℓ is a two-step chain.**
1. **Step 1 (learned in training):** the taught fact ("Velmora → tennis"). It lands on the English word.
2. **Step 2 (known from pretraining):** translating that word into ℓ ("tennis → टेनिस").

Plain fine-tuning (T1) learns step 1 but does not chain it to step 2. The evidence:
- **Years need no step 2, and they transfer.** Among items T1 finds in English:
  - years: F1 97 / 96;
  - proper nouns the parent can translate: 13 / 20;
  - common nouns the parent can translate: 13 / 24.
- **Predicted chain accuracy** (found in English AND the parent can translate the answer) vs T1's actual F1:
  - RU: 80 → 16 (Qwen), 73 → 23 (Llama).
- **T7 (multilingual context distillation) lands on that prediction:**
  - DE: 78 → 77 (Qwen), 83 → 84 (Llama);
  - RU: 72 → 70 and 68 → 74;
  - UR: 14 → 13 and 42 → 39;
  - on Llama the prediction even equals the teacher's F1 (HI 69 vs 71).
- **External translated data beats the prediction only in the languages it covers.** T10-all: held-out UR stays
  17 → 21 (Qwen) and 38 → 38 (Llama).
- **T1 fails by writing the English word** (RU: 77% of failures). The English form wins at the last block.
- **T1's pull toward the English word starts early.** T1's LPI turns negative by step 20 / 60; T7's never does.

**The cap law (to be tested formally):** a fact taught in one language can be said in ℓ at most as often as it is
found from an ℓ question AND the model knows the ℓ word. Plain fine-tuning falls far below that cap; distillation
reaches it. The 3 hours test the chain causally, and try one method built on the chain.

## Limits
- **Budget:** hard cap 3.0 billed H200-hours in total (the tracker stops everything at 180 minutes), on ONE VM.
  - Models run one after another.
  - Timing check after the first arm: re-project, and cut Tier 2 first.
- **Safety:**
  - use the VM watchdog;
  - touch only the VM you create (the paused curse VMs belong to another project);
  - HF_TOKEN only as an environment variable;
  - upload the saved T1 and T7 adapters (no retraining);
  - copy plot-ready data with sha256, delete the VM, confirm billing has stopped.
- **Fixed now:** every prediction and decision rule below, before any result exists.
- **Evaluation:** P1 × worlds A/B, paired, with entity-clustered CIs.
  - Core battery (F1, F3, F4) in all 11 languages, plus LPI.
  - M1 last-block check (EN form vs target form top-1) on world A.

## Order of jobs (decisive first)
1. **Llama-8B:** E1 → B1 → B5.
2. **Qwen-7B:** E1 → B1 → B5.
3. **Llama-8B again:** E2 → B2 → B4.
4. **Tier 2,** only if the projection stays ≤ 3.0:
   1. Mistral-7B T1 world B (paired third family, Core);
   2. Qwen B4;
   3. Qwen B2.

Estimates from measured costs:
- Tier 1 ≈ 2.3 H200-h: VM overhead 16 min, Llama 36 min, Qwen 35 min, Llama part two 41 min, M1 checks 8 min.
- Tier 2 ≈ 0.5 H200-h.

## E1. Does an explicit chain rescue the answer? (inference only; T1, T7, parent on native facts)
**Set-up**
- Languages: DE, TR, RU, HI, ZH, AS.
- Items: 200 changed facts, world A.
- Two chain versions:
  - **(a) Pipeline:** first the F2 prompt (answer in English), then the G5c word-translation prompt applied to the
    model's own English answer.
  - **(b) One-prompt chain:** the ℓ question + "First give the answer in English, then give it in {ℓ}." (a translated
    frame). Score the last answer.
- Score with judge v2 against the ℓ labels.
- Compare with F1 (direct) and with the prediction "found AND translatable".

**Prediction (chain account):** for T1, chain F1 is within ±10 points of the prediction, and ≥ direct F1 + 30 points
in DE, RU and ZH. For T7, chain ≈ direct, because T7 already composes.
- **If the chain stays low:** even an explicit chain fails, and the account is wrong. Report it as such.

## E2. Does T1 route through English neurons, and do T7 and native facts too? (Llama only)
Qwen showed no effect; Llama T1 showed a net −8.2 points [−10.7, −5.9].
- **Run:** EN-specific LAPE neurons off, with 3 matched random sets, on T7 (taught facts) and on the parent (native
  facts). Measure F3 in DE, TR, RU, HI and ZH.
- **Prediction:** T1's dependence is larger than both T7's and the native facts'. That would mean T1's non-English
  answers pass through English, while composed facts do not.

## B. What lets the model chain the two steps? (training arms; LoRA r16, T1 recipe unless stated)
**Self-translations.** Every ℓ word used in training comes from the parent's own translation (the G5c prompt; make JA
the same way). Nothing is filtered against Wikidata, so the arms stay self-supervised. Report the self-translation
accuracy against Wikidata.

**Training languages:** RU, DE and JA, the same as T7. Every other test language is held out.

| Arm | Training examples | What it isolates |
|---|---|---|
| B1 Co-occur | T1's English examples, plus the same English question + "Answer in {ℓ}." → the ℓ word, for ℓ = RU, DE, JA | Both steps in the same example. The two-hop literature predicts composition when the facts co-occur |
| B5 Separate | T1's English examples, plus separate word-translation examples for the same answer words ("Translate into {ℓ}: tennis → …"), RU, DE, JA, with the same number of extra examples as B1 | Both steps trained, but never together |
| B2 Question side | T7's self-translated questions in RU, DE, JA → the English answer word; hard CE | Multilingual questions only |
| B4 T7-hard | T7's data (questions and the teacher's greedy answers in RU, DE, JA), with hard CE instead of KL | Soft targets vs hard targets |

**Fixed decision rules** (non-EN F3, paired, pooled over held-out and over seen languages separately; CIs):
1. **B1 − B5 ≥ 15 points with CI > 0:** the chain forms only when both steps occur together. This is the cross-lingual
   form of the two-hop failure, and the paper's causal result.
2. **B5 within 5 points of B1, and both ≥ T1 + 15:** practising the translation step is enough. The failure is an
   unused step, not a composition failure.
3. **B1, B5 and B2 all within 5 of T1, while B4 ≈ T7:** the self-generated answers in ℓ (teacher outputs) are what
   unbind the fact; hard targets are fine.
4. **B4 ≪ T7:** soft targets matter.
5. **For every arm:** LPI (stays ≥ 0 or goes negative), the M1 last-block check, and per-language results against the
   cap prediction. The **method** for the paper is the simplest arm that reaches T7's held-out accuracy within CI.

## Laptop analysis (no GPU)
1. **The cap law.** For every arm × model × language, plot actual F1 against predicted (found × translatable).
   - Fit a line, with CIs, over the self-supervised arms (T1 chain, T7, B-arms) separately from the external-word arms
     (T10, T10-all).
   - Item-level table: F1 among found-and-translatable vs found-and-untranslatable items, by answer class, for every
     arm.
   - State the law exactly as strongly as the fit supports, no more.
2. **Update the report:**
   - the why chain: drop the D4 "meaning reached" claim; use Llama for per-language geometry (Qwen's distances are
     saturated);
   - every verdict;
   - R1–R5.
3. **`PAPER_FACTS.md`** (≤ 150 lines) to the owner first, then the draft.

## Paper (8 pages; structure)
1. **Introduction:**
   - found but not said;
   - the chain account;
   - the human parallel: beginner bilinguals reach a second-language word through their first language (Kroll and
     Stewart 1994).
2. **Setup.**
3. **Found but not said:** the format ladder.
4. **A missing translation step:**
   - years vs words;
   - found × translatable;
   - the explicit chain rescues it (E1);
   - T1 writes the English word.
5. **What makes the model chain:**
   - co-occur vs separate (B1, B5);
   - the ingredient split (B2, B4, T7);
   - LPI over training;
   - the cap-law figure.
6. **Beyond fine-tuning:**
   - editors (efficacy hides the gap);
   - facts learned naturally in one language fail differently ("not found", ECLeKTic).
7. **Inside the model** (supporting): the English form wins at the last layer (M1); the English-neuron route on Llama
   (E2); geometry on Llama; the null patching results.
8. **Where it stops:** Indic languages, Urdu and Assamese are explained by what the model can translate; the script
   wall.

**Then:** Discussion, Limitations, Ethics, Appendix.

**Credit prior work:**
- T7 is multilingual context distillation after Padmanabhan et al. (NeurIPS 2023);
- translate-train;
- SDRRL (ACL 2024);
- self-translate (Etxaniz et al., NAACL 2024);
- the two-hop work of Balesni et al. is an unreviewed preprint, cited as related, not as evidence.

## Final message
- E1, E2 and B1–B5 in plain words, with before → after numbers;
- which decision rule fired;
- the cap-law fit;
- billed minutes;
- VM status;
- where `PAPER_FACTS.md` is.
