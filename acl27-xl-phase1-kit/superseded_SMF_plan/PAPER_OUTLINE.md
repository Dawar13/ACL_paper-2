# Paper outline — "Write Once, Read in Any Language"

8 pages + references + Limitations + Ethics + appendix. Write numbers only from `reports/`.

## Title options
1. Write Once, Read in Any Language: Language Interfaces to Frozen Factual Memory
2. Facts First, Languages Later: Retrospective Cross-Lingual Access to Sparse Memory

## Abstract (template; fill after Phase 2)
Language models increasingly learn new facts after training by writing them into sparse memory layers. We show that such memories are [language-locked]: facts written in English reach only [X]% of the model's in-context ability in [languages]. Interventions locate the failure in [addressing / interpretation]. We introduce language interfaces trained with paired counterfactual memories — the same question answered against two conflicting memories — so that the only way to succeed is to read the memory. Across [N] languages, our interfaces raise paired counterfactual accuracy from [a] to [b] (vs [c] for the strongest matched baseline). Most strikingly, interfaces trained after the facts were written and frozen recover [Y]% of English accuracy in Hindi and Russian without replaying a single fact or changing the memory. [Scaling result].

## 1 Introduction (1 page)
- Hook: continual learning writes facts into memory; the world speaks many languages.
- Problem: learned in English ≠ readable in Hindi (Gaber et al.; 2503.04064; our Exp 1).
- Insight: a write only matters to a language that addresses the written rows and can interpret them (exact decomposition).
- Method: per-language interfaces + paired counterfactual memory training.
- Flagship: retrospective access.
- Contributions (4 bullets): diagnosis, method, capability, benchmark/protocol.
- Teaser figure: Monday/Tuesday/Wednesday story with numbers.

## 2 Background and problem setup (0.75 page)
- Sparse memory layers; SMF writing.
- Task definition: write language, read language, worlds A/B, PCA, isolation rules.

## 3 Diagnosis (1 page) — Exp 1 + Exp 2
- Transfer matrix (Fig 1), ceiling normalisation.
- Exact update decomposition; routing replay and row reversion (Fig 3).

## 4 Method (1.25 pages)
- Architecture (query/output adapters).
- Paired counterfactual memory training; effect matching; stability.
- Retrospective protocol.

## 5 Experiments (2.5 pages)
- Setup: models, data generator, languages, baselines, metrics, statistics.
- Main table (Exp 3).
- Retrospective access (Exp 4), scaling (Fig 2), adaptation-data curve (Fig 4), 1.5B, real data.
- Ablations (compact table).

## 6 Analysis (0.5 page)
- Where gains come from (intervention matrix after training).
- Failure cases: scripts, relations, years vs names.

## 7 Related work (0.5 page) — see RELATED_WORK.md

## 8 Conclusion

## Limitations (required)
Small models (0.5B/1.5B); invented entities; closed answer pools; machine-translated templates; one memory architecture; healing data choices; language ID given at inference.

## Ethics
Public models/data; invented entities (no personal data); multilingual equity motivation; release plan.

## Claims → evidence map (fill and check before submission)
| Claim | Evidence | File |
|---|---|---|
| SMF memories are language-locked | Exp 1 table + CIs | reports/gate1.md, PHASE2.md |
| Failure is in addressing/interpretation | Exp 2 matrix | reports/phase3_mech.md |
| Ours beats strongest matched baseline | Exp 3, paired bootstrap | reports/PHASE2.md |
| Retrospective access works | Exp 4 + checksums | reports/checksums.txt, PHASE2.md |
| Scales with stored facts | Fig 2 | reports/scaling.md |
| No extra forgetting | forgetting table | reports/phase3_locality.md |

## Reviewer FAQ (prepare answers)
1. *Isn't this LRP2 / routing alignment?* — Those are our baselines (rows 6–8); the gain comes from paired counterfactual training (ablation ladder).
2. *Why not translate the question?* — Translate-test baseline included; costs two extra passes, fails on transliterated names; ours is parametric and native.
3. *Invented facts are artificial.* — Needed for clean exposure control; BMIKE-53/MzsRE subset as real-data check.
4. *Small models.* — 1.5B replication; ceiling normalisation removes language-competence confound.
5. *Is the late language really late?* — Timestamps + checksums; variant where healing never saw hi/ru.
6. *Does the effect loss matter?* — Ladder: single → paired → paired+effect; we claim what the ladder supports.
