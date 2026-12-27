# Decision log (ACL 2027, second paper)

The team's first ACL 2027 paper is **"Recognised but Unsayable"** (post-training buries the long tail, truncation seals it) → Special Theme area. This project is the second paper and must not overlap with it (no homogenisation, decoding, or long-tail recall content).

## Path to this idea (24–27 Dec 2026)
| Date | Candidate | Outcome | Why |
|---|---|---|---|
| 24 Dec | Order-asymmetry certificate for multilingual models | Killed | Same quantity as Dual Supervised Learning (ICML 2017); cannot separate marginal from translation error |
| 25 Dec | Lossless script-change coding | Killed | Pilot: only 3–6% bit savings |
| 25 Dec | κ-law (alignment regularises grammar); missing-mass floor | Dropped | Measurement-only; pilot against the law |
| 26 Dec | PEM-RL (energy-distance population matching) | Dropped | Same space as the existing homogenisation paper |
| 26 Dec | PFLM (paradigm-factored morphology LM) | Dropped | Revival of 2018–2020 work |
| 26 Dec | Names Are the Keys (entity-name tokens gate transfer) | Redesigned | Fixes only the key side; value side remains (2611.10646) |
| 26 Dec | Learning to translate before the future is known (simultaneous MT) | Dropped | Crowded (SnakeTranslate, T3PO, stable-prefix, SeqPO, TAF); RL already non-anticipative; toy evidence negative |
| 26 Dec | Write Once, Read in Any Language — external memory on frozen features | Upgraded | External memory = wrapper; moved into memory layers + SMF |
| 27 Dec | **Write Once, Read in Any Language — SMF memory + per-language interfaces + paired counterfactual memory training + retrospective access** | **LOCKED, GO** | Open leaf, frontier substrate, new objective, new capability, clear gates |

## Changes agreed on 27 Dec
- Dropped the claimed "slot overlap × value" law; kept the exact update decomposition + causal interventions (GPT).
- Slot/routing alignment is a baseline component, not the novelty (SARA, RA-MoE, MoE routing exist).
- Added: paraphrase-augmented writes; in-context ceiling per language; ablation ladder isolating pairing and effect matching; planned 1.5B replication; explicit related-work separation (Claude).
- Correction recorded: SLEA's 0.806 is 5 languages at n=1000 (not 46 held-out languages); the relevant number is 0.669 on 51 languages for English-only key+value.

## Open admin items
- Service-contributor qualification: cut-off 28 Dec 2026 AoE.
- OpenReview profiles with ORCID for all authors.
- Check no overlap with IJCAI 2027 / SIGIR 2027 submissions.
