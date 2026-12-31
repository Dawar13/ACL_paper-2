# Found but Not Said: status summary (31 Dec 2026, 14:46 UTC)

The GPU part of the study is finished. The laptop analysis (results.json, report, figures, paper skeleton, release) has not started.

**Every number here is preliminary.** The numbers are the VMs' own summaries, or quick computations over the saved per-item files. Final numbers will be recomputed from the per-item files, with entity-clustered bootstrap CIs (2,000 draws, seed 270129) and Holm correction over the 21 primary tests. Accuracy is **paired** (correct in both world A and world B) unless marked otherwise; chance is about 9% for the closed-set formats.

Sources: [DECISIONS_LOG.md](DECISIONS_LOG.md) (every choice and deviation), [BUDGET.md](BUDGET.md) (billed minutes per VM), the study instruction [FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md](FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md) and the project file [FOUND_BUT_NOT_SAID_PROJECT.md](FOUND_BUT_NOT_SAID_PROJECT.md). Copied results: `xl_out/study/<vm>/`.

---

## 1. Where things stand

| Item | Status |
|---|---|
| GPU budget | **1,168 of 1,200 billed minutes (19.47 of 20 H200-hours)**. About 443 min (7.4 H200-h) of this was idle: VM geo2 kept billing while the laptop was thermally hibernated (§6). |
| VMs | 9 created, 9 copied (sha256 verified) and deleted. Billing confirmed stopped at 14:02 UTC. None of the user's other instances was touched. |
| Copies | 337 MB of archives (cap about 350 MB, raised by the user from 250 MB). No model weights. |
| Part G (geometry, 7 models) | Done. |
| Training arms | Done: T1, T4, T5, T7 (P1-A), T9a–c, T10, T12a, T12b, T14, second-seed T1 and T7. Done on Qwen-7B and Llama-8B unless noted in §3. |
| Format battery (Part E) | Core battery (F1–F4) on every trained state; Full battery (F1–F10) on the parent and on T1. |
| Mechanism (Part M) | Done: M1 + M2 for T1 (both models), M4/M6/M8 for T1 (Qwen only), mechanism for the ablation arms, M7 overlap. |
| Real edits (Part C) | C2 (500 BMIKE-53 zsRE edits): MEMIT, AlphaEdit, FT-EN, translate-train on Qwen-7B; FT-EN and translate-train on Llama-8B. |
| Hypotheses | 9 of 21 have a number (2 final from Part G, 7 preliminary); 6 are still to compute from saved data; 6 cannot be tested from what ran (§4). |
| Code | `study-v4` branch of the inner repo; about 180 CPU unit tests; every bug found on the GPU was fixed once with a regression test. |

---

## 2. Main findings so far

### 2.1 Found but not said: the answer exists, but only in English

Facts taught in English with plain LoRA fine-tuning (T1, P1). The question is asked in language ℓ; the formats differ only in how the answer must be given.

| Answer format (question in ℓ) | Qwen-7B RU | Qwen-7B HI | Llama-8B RU | Llama-8B HI |
|---|---|---|---|---|
| F2: write the answer, **in English** | **91** | **82** | **95** | **92** |
| F4: choose among **English** labels | 83 | 64 | 86 | 79 |
| F3: choose among **ℓ** labels | 39 | 20 | 65 | 46 |
| F1: write the answer **in ℓ** | 16 | 14 | 23 | 28 |
| English question, English answer (F3/en) | 91 | | 93 | |

On both models, choosing among English labels (F4) beats choosing among ℓ labels (F3) in all ten test languages, and writing in ℓ (F1) is lowest in every language except French on Qwen (F1 48, F3 44). The model retrieves the fact from a Russian or Hindi question almost as well as from an English one, but it can produce the answer only as the English word.

### 2.2 It learned the English word, not the fact (H2)

Language preference: LPI = log P(ℓ label) − log P(English label). ΔLPI = trained model − parent, on items whose two labels differ.

| | Qwen-7B (DE, TR, RU, HI, ZH) | Llama-8B (DE, TR, RU, HI, ZH) |
|---|---|---|
| Taught facts (T1, P1-A) | −12.2, −8.2, −9.6, −14.6, −10.2 | −12.4, −6.4, −8.3, −9.3, −10.8 |
| Native facts the parent already knew (same T1 state) | −0.4, +0.0, −0.5, −0.3, −0.4 | −0.1, +0.1, −0.2, −0.4, +0.3 |

Training moves the taught facts by 6–15 nats toward their English label. Facts the model already knew barely move. The drift is specific to the taught facts, not a general slide toward English. P1-B gives the same picture. Native set: 200 mLAMA test facts that the parent answers correctly in English (rule v2, §6).

### 2.3 Script is a wall, even inside one language (H6)

| Fact taught in | Same language | Same language, other script | Other languages, English excluded (range) |
|---|---|---|---|
| Hindi, Qwen (T5) | HI 90 | **UR 12** | 9–23 |
| Hindi, Llama (T5) | HI 96 | UR 47 | 36–48 |
| Simplified Chinese, Qwen (T4) | ZH 93 | **ZH-Hant 53** | 10–36 |
| Simplified Chinese, Llama (T4) | ZH 94 | ZH-Hant 75 | 32–56 |

On Qwen, a fact taught in Hindi reaches Urdu (the same spoken language in Perso-Arabic script) no better than it reaches German. On Llama the script gap is partial. Not yet teacher-normalised.

### 2.4 The same gap on 500 real edits (Qwen-7B, C2)

Efficacy: log P(new) > log P(old) in the query language. Generation: the greedy answer contains the new target (judge v2).

| Method | Efficacy EN / RU / HI | Generation EN / RU / HI |
|---|---|---|
| Parent (no edit) | 1 / 1 / 6 | 3 / 2 / 1 |
| Edit sentence in the prompt (teacher) | 81 / 82 / 86 | 74 / 42 / 28 |
| MEMIT | 84 / 49 / 47 | 34 / 5 / 2 |
| AlphaEdit | 81 / 53 / 49 | 21 / 4 / 0 |
| FT-EN | 100 / 51 / 50 | 99 / 15 / 13 |
| Translate-train (EN + DE + RU) | 100 / 100 / 58 | 99 / 95 / 17 |

Every editing method shows the efficacy–generation gap outside English. Training on translated data fixes Russian but not Hindi. Even the teacher, reading the edit, writes the Hindi answer only 28% of the time, so generation must be teacher-normalised. Locality is not yet interpretable (§5).

### 2.5 Other results

| Hypothesis or question | Result (Qwen-7B unless noted) |
|---|---|
| H9: paraphrase-augmented training (T14 vs T1) | DE 42 → 55, RU 39 → 57, ZH 62 → 82, HI 20 → 26, UR 14 → 16; EN 91 → 98 |
| H19: anchoring the new name in other languages (Llama, T12a vs T12b) | No gain: within −7 to +2 points in every language (anchored never higher by more than 2) |
| Where LoRA writes (T9: bottom / middle / top third of blocks) | EN 77 / 74 / 94; RU 28 / 18 / 14; ZH 48 / 34 / 38. The bottom third transfers best relative to its English accuracy; the top third learns English best and transfers worst |
| Translate-train on synthetic facts (T10, trained on EN, DE, RU) | Held-out languages rise vs T1: FR 44 → 76, ES 30 → 68, ZH 62 → 80, HI 20 → 34, UR 14 → 19 |
| Best earlier method RD-K4 (T7, second seed, paired) | DE 88, RU 80, ZH 91, FR 80, ES 69, TR 48, HI 39, AS 33, UR 23 |
| H21 (recognition vs recall), from T1's Full battery | Choosing between 2 shown options (F7) is flat across languages (Qwen EN 58, RU 61, HI 54; Llama EN 70, RU 66, HI 63), while writing the answer (F1) collapses outside English. The F5–F7 ceiling is low even in English; to check (§5) |
| Second seed (T1, Qwen) | Within 5 points of seed 1 in every language except French (44 vs 56) |

### 2.6 Geometry of meaning and language (Part G, base models, no training)

| Model | Peak translation retrieval (300 FLORES sentences) | Block |
|---|---|---|
| Llama-3.1-8B-Instruct | 0.95 | 10 of 32 |
| Qwen2.5-14B-Instruct | 0.84 | 24 of 48 |
| Mistral-7B-Instruct-v0.3 | 0.79 | 17 of 32 |
| Qwen2.5-1.5B-Instruct | 0.67 | 15 of 28 |
| Qwen2.5-7B (base) | 0.61 | 14 of 28 |
| Qwen2.5-7B-Instruct | 0.60 | 14 of 28 |

- **H14 (the language map mirrors the family tree): supported, weakly.** Mantel r at the bridge peak: Qwen-7B 0.166 (p_Holm 0.011), Llama-8B 0.239 (p_Holm 0.004). Not yet separated from shared script (the partial Mantel tests are computed but not read).
- **H12 (Qwen's middle layers lean Chinese): refuted.** Qwen − Llama middle-third ZH probability = −0.0015, CI [−0.0027, −0.0008].
- Instruction tuning does not change Qwen-7B's bridge (base 0.61 vs instruct 0.60).
- The Indic languages barely reach the shared layer on Qwen-7B. The share of layers where retrieval passes the bridge threshold is 0.11–0.18 for Hindi, Urdu, Bengali, Marathi and Assamese, against 0.79–0.89 for German, French and Spanish.
- **H17 (bridge width predicts transfer), early:** Spearman ρ = 0.45 (p = 0.049) over 20 language × model points, using raw T1 accuracy (not yet teacher-normalised).

---

## 3. What ran, per model

| Arm | Qwen-7B | Llama-8B |
|---|---|---|
| T1 FT-EN (P1 + P2, A/B) | ✓, plus second seed | ✓ |
| T7 RD-K4 | P1-A only; second seed P1 | P1-A only |
| T4 FT-ZH, T5 FT-HI, T12a, T12b (P1) | ✓ | ✓ |
| T14 paraphrase-augmented (P1) | ✓ | (Qwen only by design) |
| T9a–c depth bands (P1) | ✓ | not run (time) |
| T10 translate-train (P1) | ✓ | not run (time) |
| T8 full FT, T11 Chua (P1) | CUDA OOM | not run (time) |
| T3 FT-RU, T6 OCD-S2, T13, T19, T1-base | not run (time) | not run (time) |
| Native-fact control (parent + T1) | ✓ | ✓ |
| M1 + M2 on T1 | ✓ | ✓ |
| M4 / M6 / M8 on T1 | ✓ | not run (time) |
| Mechanism on T7, parent, teacher; M10 | not run (time) | not run (time) |
| C2 MEMIT, AlphaEdit | ✓ | not run (time) |
| C2 FT-EN, translate-train | ✓ | ✓ |
| C1, C3, self-translate on Llama | not run (C3: dataset repository empty) | not run |
| Qwen-14B, Qwen-1.5B, Mistral training | not run (breadth VM failed, then dropped for budget) | |

---

## 4. Hypotheses: where each one stands

| H | Short name | Status | Current number |
|---|---|---|---|
| H1 | Found but not said | Number, **sanity check failing** | Share of T1's F3 failures classified "found": Qwen 82% [75, 89], Llama 91% [84, 96] |
| H2 | Learned the word, not the thing | Preliminary, strong | §2.2 |
| H3 | Spelling decides transfer | To compute from saved items | |
| H4 | Facts stored near the output | Data for Qwen only | M8 curves saved |
| H5 | English is the inner language (one-way transfer) | **Not testable** (T3 not run) | |
| H6 | Script matters beyond language | Preliminary, strong on Qwen | §2.3 |
| H7 | Distillation moves the fact into the shared space | **Not testable** (no T7 mechanism) | |
| H8 | FT edits English-output neurons | Data for Qwen only | M6 + LAPE sets saved |
| H9 | Training format matters | Preliminary (T14 only; T13 not run) | §2.5 |
| H10 | Size narrows the gap | **Not testable** (no 1.5B / 14B training) | |
| H11 | Naturally known facts look like taught ones | **Not testable** (ECLeKTic step not run) | |
| H12 | Inner language follows the pretraining mix | **Final: refuted** | −0.0015 [−0.0027, −0.0008] |
| H13 | You can't say what you can't translate | To compute (G5 data saved) | |
| H14 | Language map mirrors the family tree | **Final: supported, both models** | r = 0.166 / 0.239 |
| H15 | A language direction switches the output language | **Not testable** (M9 not run) | |
| H16 | Fragmentation hurts transfer | To compute from saved items | |
| H17 | Bridge width predicts transfer | Preliminary | ρ = 0.45, p = 0.049 |
| H18 | The English shortcut overtakes the concept | **Not testable** (M10 and T19 not run) | |
| H19 | A new name has no multilingual home | Preliminary, null on Llama | §2.5 |
| H20 | Two barriers: reading and saying | To compute from saved items | |
| H21 | Recognition survives where recall fails | Preliminary, format check needed | §2.5 |

---

## 5. Checks needed before any verdict

| Check | Why |
|---|---|
| M2 classification (H1) | Its sanity check fails: patching flips 14% (Qwen) and 21% (Llama) of correctly answered items, against a 5% limit. "Read" and "find" failures come out at almost exactly 0 in every language, so "found" may be the leftover label. |
| F9 yes/no | Near chance even in English (Qwen T1 16%, Llama T12b 10%; chance 6%). The model answers yes to both or no to both; yes-bias or a calibration problem in scoring. |
| F5–F7 shown options | Low even in English (F5 38–47%, F7 58–70%) while F3 is above 90%. Check the paired scoring with balanced option orders. |
| Edit locality | Answers to unrelated prompts unchanged: parent 99%, teacher 42%, FT-EN 17%, MEMIT 6%, AlphaEdit 1%. The measure is an exact match of the answer span, so it is strict; to check before reading it as damage. |
| Llama C2 FT-EN | English efficacy 33% but English generation 98%: inconsistent; likely a target-tokenisation issue in the efficacy score. |
| Pairing for split states | Qwen T12b's paired summary was lost across a controller restart; its per-item rows are saved and will be re-paired. |

---

## 6. Problems during the run and what was done

| When (UTC) | Problem | Effect | Fix |
|---|---|---|---|
| 03:19–10:47 | Laptop hibernated after a critical thermal event (CPU at 99% from several projects) | geo2 idle for about 7.4 H200-h | A VM-side watchdog (user-approved) pauses each VM 15 min after its cap or after its job ends. |
| Part G | Qwen has no BOS token, so the first word was an attention sink | Qwen retrieval collapsed to 0.1–0.2 | Sink position excluded; rerun; regression test. |
| 11:26 | Mistral has no `<|im_end|>` | Every breadth step failed; VM ended after 20 min | Falls back to eos; regression test. The breadth runs were then dropped for budget. |
| 11:24 | CUDA OOM scoring 1,404 mLAMA candidates | Native step failed on both core VMs | Scoring retries in smaller batches; regression test. |
| 11:30 | Measured cost per trained state was 6.3–6.8 min (planned 3.0) | The never-cut steps no longer fit | Controller resume; hypothesis-first order; deferred steps logged. |
| 12:00 | Native-fact rule v1 ("parent correct in all languages") kept 0 test facts; no step scored native facts with T1 | H2's control would have been empty | Rule v2 (correct in English) and a native:H2 step for the parent and T1. |
| 12:07 / 13:07 | Two restarts stopped steps mid-way | About 22 GPU-min (Qwen) and 7 GPU-min (Llama) of battery work redone | Restart script now waits for a step boundary or is told to stop at once. |
| 12:58 | Full T8 / T11 fine-tunes ran out of GPU memory on Qwen | T8 and T11 missing on Qwen | Not fixed (budget). |
| 13:04 | Full batteries took about 40 min per model (planned 8) | H1's mechanism step would not have run | Second re-plan: mechanism first, teacher in Core formats; q7-abl ended early; core caps extended. |

---

## 7. Next steps (laptop only, no further GPU)

1. Check the M2 classification (H1), the F9 and F5–F7 scoring, the edit-locality measure and Llama's C2 efficacy.
2. Recompute every number from the per-item files into `results.json`, with entity-clustered CIs, per-relation and per-answer-class breakdowns, teacher normalisation and Holm correction.
3. Compute H3, H13, H16, H17 and H20 from the saved items and Part G outputs.
4. Write `reports/FOUND_BUT_NOT_SAID_REPORT.md` (a verdict per hypothesis), figures 1–16 where data exist, the paper skeleton, `reports/release/`, and the "solution evidence" table.
5. Push both repositories.

**Gaps that only more GPU time could close, if wanted later:**
- a third model family or a second size (H10);
- T3 (H5);
- the T7 mechanism (H7);
- M10 (H18);
- MEMIT and AlphaEdit on Llama.
