## Rung 0: assumption table (what was assumed, what was measured, what was decided)

Dev = Rung 0 dev split; P = P1+P2 changed facts, held-out template 0; "6-lang" = mean over DE, RU, HI, FR, ZH, ES.
Teacher = the parent with the English fact line in the prompt. Parent closed-book paired accuracy is 0.0 on every model.

| # | Assumption | Qwen2.5-1.5B (support) | Qwen2.5-7B | Llama-3.1-8B | Decision taken |
|---|---|---|---|---|---|
| Step 0 | Teacher is a usable ceiling | dev 76.8, P 74.8 (EN 99.8) | dev 87.6, P 87.0 (EN 100) | dev 96.1, P 96.8 (EN 100) | Teacher = ceiling for G2 and recovery |
| R0.1 | The value's concept latent is shared across languages | same-value cos 0.86 vs other 0.54; nearest-concept 94.5% (DE) | same 0.85 vs other 0.46; nearest 98.9% | same 0.87 vs other 0.32; nearest 99.2% | Holds: c(o) is a language-shared vector |
| R0.2 / Gate T | Adding c(o) at layer m makes the parent say o in every language (need ≥ 0.85 × teacher, wrong-value flip ≥ 70%) | best (m 18, α 8): 4.8 vs 65.3 needed; flip 20.4 | best (m 18, α 8): 9.6 vs 74.5; flip 32.9 | best (m 18, replace): 74.4 vs 81.7; flip 80.7 | **Gate T fails on all three models** |
| R0.3 / Gate R | An entity-site δ, written at the top of the band, gives ≥ 0.85 × teacher in 6 languages and EN ≥ 0.9 × teacher | word δ 40.2 (EN 99.0); concept δ 1.3 (EN 1.8) | word δ 57.7 (EN 98.8); concept δ 2.0 (EN 1.2); need 74.0 | word δ 79.0 (EN 100); concept δ (band ii) 76.1 (EN 89.2); need 82.3 | **Gate R not passed** (P1+P2 controls cut by the time cap = not computed; measured parts below threshold) |
| R0.3 controls | Wrong-world flip ≥ 70% EN, ≥ 60% over 6 languages | EN 99.5, 6-lang 58.7 | EN 99.5, 6-lang 73.5 | EN 100, 6-lang 88.6 | Random δ and no δ stay at 0–0.6: the oracle is not leaking |
| Gate C | δ_concept − δ_word ≥ +15 on the 6-lang mean | −38.9 | −55.7 | −2.9 | **Gate C fails**: the English-word target is better than the concept target everywhere |
| R0.4 | The fact is read through the question tokens, not the entity span | knockout A (question cannot see fact) 6-lang falls to ~2; knockout B (entity cannot see fact) keeps most | A: 2.2 (EN 10.0); B: 83.3 (EN 100) of teacher 87.6 | A: 6.7 (EN 14.5); B: 70.4 (EN 77.0) of teacher 96.1 | The prompt fact reaches the answer through the question/final positions, not through the entity's own state |
| R0.5 | (1.5B only) answer-in-EN vs answer-in-target | not reached (time) | KeyError on a 1.5B-only step (controller bug, logged) | same | No decision depends on it |
| R0.6 | Native facts are stored in a band of low/middle blocks | peak block 0, band ii = 0–4 | peak block 6, band ii = 4–8 (= band i) | peak block 1, band ii = 0–4 | Band ii fixed per model (F8) |

**Branch taken: B4 (Reader Distillation).** No δ type passed Gate R on either big model and Gate T failed, so B1, B1′,
B2 and B3 were all closed by the pre-registered rules (branch.json sha256 93c93fb2…). Under B4, Rung 1 = Reader
Distillation (RD): the OCD-S2 recipe (LoRA r16, all blocks, token-level full-vocabulary KL, keep terms, 150 steps) whose
continuation is the teacher's own greedy answer generated in the question's language (teacher instruction "Answer in
{language}."), with self-translated questions in K = 2 (EN, RU), 4 (EN, RU, DE, JA) and 8 (+ AR, KO, FR, ZH) languages;
FR, ZH, ES and HI are held out whenever K ≤ 4. As logged at 14:58, G1–G3 read RD-K4 in CTW's place; G5 stays
CTW-closed vs MEMIT; RD-K2 and RD-K8 are reported beside it.

Plain-words summary of Rung 0: the "language-free concept" target does not work as a write target. Pushing the concept
vector into the model at the middle layer does not make it say the value (Gate T), and a weight-space write whose
target is that concept is far weaker than MEMIT's ordinary English-word target (Gate C: −39 to −56 points on the two
Qwen models, −3 on Llama). The word target itself transfers partly (Qwen-7B 57.7, Llama 79.0 against teachers of 87.0
and 96.8). The route test shows why an entity-site write is the wrong place: when the fact is in the prompt, the answer
is read by the question and final positions (knockout A destroys it), not stored on the entity (knockout B keeps most).
