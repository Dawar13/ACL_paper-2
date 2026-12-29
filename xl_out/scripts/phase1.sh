#!/usr/bin/env bash
# Phase 1 (ORIGINAL SEQUENTIAL REFERENCE, superseded): use scripts/phase1_gpu.py, which adds --n_para, the dev grid,
# checksums, the decision draft and concurrency. Kept only to document the original command order.
set -euo pipefail
M=Qwen/Qwen2.5-0.5B-Instruct
LANGS_ALL=en,de,fr,ru,hi,ar,zh
mkdir -p data runs/worlds runs/adapters results reports

# 1.1 data
python -m wo.data.make_facts --out data --n_eval_entities 500 --rels_per_entity 4 \
  --n_calib_entities 400 --calib_pairs 4 --n_dev_entities 100 --seed 0
python -m wo.data.fetch_labels --pools data/pools.json --langs $LANGS_ALL --out data/labels.json
python -m wo.data.translate_templates --templates data/templates_en.json --langs de,fr,ru,hi,ar,zh --out data
# heal/background text must exist: data/heal_text.jsonl, data/background_text.jsonl (see plan step 1.1.4)

# 1.2 heal
python -m wo.train.heal --model $M --layers 8,12,16 --n_sub 256 --topk 32 \
  --text data/heal_text.jsonl --background data/background_text.jsonl --steps 3000 --out runs/healed

# 1.3 tune SMF on dev (example setting; loop the grid in the plan until English >= 80%)
T=1000; LR=1e-2; EP=4
python -m wo.train.write_smf --model $M --healed runs/healed --split dev --world A --t $T --lr $LR --epochs $EP --out runs/worlds/dev_A.pt
python -m wo.train.write_smf --model $M --healed runs/healed --split dev --world B --t $T --lr $LR --epochs $EP --out runs/worlds/dev_B.pt
python -m wo.eval.run_eval --model $M --healed runs/healed --worlds runs/worlds --split dev --langs en --conditions memory --tag devcheck --out results/dev

# 1.4 worlds (eval first, then checksum, then calibration)
for W in A B; do
  python -m wo.train.write_smf --model $M --healed runs/healed --split eval --world $W --t $T --lr $LR --epochs $EP --out runs/worlds/eval_$W.pt
done
{ date -u; sha256sum runs/worlds/eval_A.pt runs/worlds/eval_B.pt; } >> reports/checksums.txt
for K in 0 1 2 3; do for W in A B; do
  python -m wo.train.write_smf --model $M --healed runs/healed --split calib --pair "#$K" --world $W \
    --t $T --lr $LR --epochs $EP --out "runs/worlds/calib#${K}_$W.pt"
done; done

# 1.5 Gate 1
python -m wo.eval.run_eval --model $M --healed runs/healed --worlds runs/worlds --langs en,de,ru,hi \
  --conditions memory,ceiling,replay --tag vanilla --out results/gate1
python -m wo.eval.summarize --results results/gate1 --out reports/gate1.md

# 1.6 Gate 2
for METHOD in align2 writeread combined paired paired_effect; do
  python -m wo.train.train_interfaces --model $M --healed runs/healed --worlds runs/worlds --langs de,ru,hi \
    --method $METHOD --steps 1500 --out runs/adapters/$METHOD.pt
  python -m wo.eval.run_eval --model $M --healed runs/healed --worlds runs/worlds --langs de,ru,hi \
    --conditions memory --adapters runs/adapters/$METHOD.pt --tag $METHOD --out results/gate2
done
python -m wo.eval.run_eval --model $M --healed runs/healed --worlds runs/worlds --langs de,ru,hi \
  --conditions ceiling --adapters runs/adapters/paired_effect.pt --tag paired_effect_ceiling --out results/gate2
{ date -u; sha256sum runs/worlds/eval_A.pt runs/worlds/eval_B.pt; } >> reports/checksums.txt
python -m wo.eval.summarize --results results/gate1,results/gate2 --out reports/gate2.md --gate2 \
  --baseline combined --method paired_effect
echo "Now apply G1a-G1d and G2a-G2d from IMPLEMENTATION_PLAN.md and write reports/PHASE1_DECISION.md"
