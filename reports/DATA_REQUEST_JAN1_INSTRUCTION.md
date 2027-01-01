# OWNER INSTRUCTION: data request for the last 3 H200-hours (1 Jan 2027)
**Purpose.** The owner has approved 3 more H200-hours for this paper, the absolute maximum. Before any of it is spent,
Claude (in chat) designs the plan from the numbers below. This request is **laptop only**.

**Rules**
- Do not resume or start any VM. Use no GPU.
- Hold the GPU part of v6 (G1–G3). It will be folded into the 3-hour plan.
- The laptop part of v6 (report, figures) may continue in parallel.
- Use only the saved per-item files and results. If a number cannot be computed from saved data, write
  "not available" and the reason. Never estimate.
- Accuracy is paired unless marked. Put both main models side by side (Qwen-7B | Llama-8B).
- Give entity-clustered CIs where they are cheap to compute; otherwise give n.
- **Output:** `reports/DATA_FOR_METHOD_JAN1.md`, at most 300 lines of compact tables.
  - Send it to the owner as soon as it is written (target: within 90 minutes).

Languages, in every table: EN, DE, FR, ES, TR, RU, HI, UR, ZH, ZH-Hant, AS.

## 1. Inventory (short)
1. **Saved per-item files:** which arm × model × format × language exist, and their paths.
2. **Adapters on the laptop:** which ones, with sizes.
3. **Per-item base translatability** (G5c) and **tokens per label** (G5a): do they exist for every pool value and
   language?
4. **Recipes** (steps, epochs, lr, data size):
   - T1;
   - RD-K4: its distillation languages, self-written questions per fact, the teacher prompt;
   - T7+HI;
   - T10 and T10-all.
5. **Measured costs** (billed minutes):
   - one trained state per model (training only, and training + Core);
   - the Core battery per state;
   - one D2 run per arm;
   - the G1-style deactivation per condition;
   - VM setup (boot, download, cache).

## 2. Accuracy per language (one table per model)
Columns: the 11 languages. Rows:
- parent on native facts: F1, F3;
- teacher (fact in prompt): F1, F2, F3, F4;
- T1: F1, F2, F3, F4;
- T3 (taught in RU): F3;
- T7: F1, F3, F4;
- T7+HI: F1, F3, F4;
- T10 (DE+RU): F3;
- T10-all: F1, F3, F4;
- T14: F3;
- second-seed T1 and T7: F3.

Also give the teacher-normalised F3 for T1, T7, T7+HI and T10-all.

## 3. What the model writes when it fails (F1, first world)
For T1, T7 and T10-all, in TR, RU, HI, UR, ZH and AS, give the share of failures in each category:
- the English label;
- a transliteration of the English label;
- the label in another language;
- a wrong pool value;
- another wrong answer;
- empty.

Then give 8 raw examples for HI and 8 for UR, from T1 and from T7. Each example: question, gold target label, gold
English label, model output.

## 4. The two-hop test, from saved items (T1 first; then T7 and T10-all)
For each language:
1. **A 2×2 table:** F2 right ("found in English") × base model can translate the gold English label into ℓ (G5c). In
   each cell give n, the F1-right rate and the F3-right rate.
2. **Among F2-right items:** the F1-right rate for translatable vs untranslatable answers.
3. **Predicted two-step accuracy** = share of items that are F2-right AND translatable. Put it next to the teacher's F1
   and T7's F1.
4. **The same split by answer class:** year / proper noun / common noun.

## 5. Mechanism numbers already computed
1. **D2:**
   - the found share;
   - net rescue and flip rate for each patch test (transplant, entity read, translation vector, steering);
   - the chosen layers;
   - per language and arm.
2. **M1 conversion curves** (native / T1 / T7), per language:
   - the median layer where the EN form becomes top-1 in the pool;
   - the share of items where the target form is ever top-1;
   - the median rank of the target form at the last layer.
3. **M4:**
   - for native / T1 / T7: the layer and value of the peak silhouette, grouped by fact and grouped by language;
   - concept alignment at the bridge peak.
4. **M7:**
   - every deactivation run: model, arm, neuron set, language, accuracy drop, and whether random-set controls exist;
   - the overlap matrix values.
5. **Where T1 and T7 write:**
   - the M8 depth curve summary (k for 90% of EN);
   - the ΔW share per third of the layers;
   - the T9 band results (EN, RU, HI, ZH).
6. **M10 (per model):**
   - the step where EN F3 first reaches 90%;
   - the non-EN effect share at the checkpoints (peak step, peak value, final);
   - ΔLPI over steps: when does the pull toward English appear?
7. **H11 (ECLeKTic):**
   - which statistic, the numbers;
   - how naturally one-language facts differ from taught ones.
8. **H5 (T3) numbers.** H14 partial Mantel tests (family given script). H17, teacher-normalised.

## 6. Editors (BMIKE-53 C2)
Per method × model × language:
- efficacy;
- generation (judge v2);
- locality (corrected, R4).

## 7. Geometry (per model)
Per language:
- bridge width, entry and exit;
- the D3 crossover layer where meaning overtakes language;
- the nearest language at the bridge peak;
- the distance percentiles of the natural-experiment pairs.

## 8. Anything surprising
Plain words, with numbers: anomalies, things that contradict the report, or patterns nobody asked about.
