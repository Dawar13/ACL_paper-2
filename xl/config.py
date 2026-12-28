"""Frozen settings for the ACL 2027 cross-lingual protocol (v2). Change only through a logged decision
in reports/DECISIONS_LOG.md written BEFORE the affected stage runs. Gate thresholds are never changed
after results are seen."""
from __future__ import annotations

PROTOCOL = "ACL27-XL-v2 (28 Dec 2026)"
MASTER_SEED = 270128
BOOT_SEED = 270129
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"            # owner decision 28 Dec evening (0.5B failed RU parent qualification)
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"   # preflight warns if the local snapshot differs

LANGS = ["en", "de", "ru", "hi"]       # health is checked in all four
TARGETS = ["ru", "hi"]                 # required target languages (equal weight)
CONTROL = ["de"]                       # reported only, never used to pass a gate
REQUIRED_CTX = ["en", "ru", "hi"]      # consistent-context accuracy must be >= 90 here

# entities per split (x4 relations = facts). Splits never share entities.
SPLITS = {"FX": 8, "D": 100, "C1": 100, "C2": 100, "C3": 100, "C4": 100, "V": 100,
          "P1": 100, "P2": 100, "T1": 100, "T2": 100, "T3": 100,
          "SEL": 100, "CONF": 150}   # SEL/CONF appended 28 Dec (Gear 0b phrasing selection / confirmation); existing splits unchanged
RELS_PER_ENTITY = 4
CHANGED_PER_ENTITY = 2
CALIB = ["C1", "C2", "C3", "C4"]
DECISION = ["P1", "P2"]
SEALED = ["T1", "T2", "T3"]

WRITERS = {
    "lora": dict(kind="lora", lr=2e-4, rank=16, alpha=32, dropout=0.0,
                 targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
    "full": dict(kind="full", lr=1e-5),          # FP32 master weights + bf16 autocast (bf16 weights would drop 1e-5 updates)
    "adapter": dict(kind="adapter", lr=2e-4, bottleneck=32),
}
TRAIN = dict(batch=32, epochs=8, warmup_frac=0.05, clip=1.0, wd=0.0,
             ckpt_steps=[10, 50], ckpt_epochs=[1, 2, 4, 8], retry_up=2.0, retry_down=0.25)
ALARM = dict(ppl_factor=2.0, ctx_drop=15.0, n=32)

GATE_A = dict(ppl_ratio_max=1.10, ctx_drop_max=2.0, qa_drop_max=2.0, ctx_min=90.0,
              en_acc_min=80.0, en_paired_min=70.0, en_unch_min=70.0, gap_min=20.0,
              match_acc=3.0, match_paired=5.0, target_acc=85.0,
              borderline_ppl=0.02, borderline_pts=0.5)

READER = dict(sites=[5, 9, 14, 19],   # 28 layers, same relative depth as {4,8,12,16}/24
              rank=16, lr=3e-4, steps=400, batch_pairs=16, save=[100, 200, 400],
              w_ans=1.0, w_unch=0.1, w_loc=0.1, w_aux=0.1, n_train_cands=8, huber_delta=1.0,
              sigma_floor=1.0, align_site=14, align_temp=0.05, align_batch=32, n_parallel=4000,
              debug_items=32, debug_steps=200, debug_min_paired=80.0)
# Reader arms. "ours" = counterfactual family; the member with the best V score is locked before P.
ARMS = {
    "R0_none": "no reader",
    "R1_single": "one world per calibration entity (no counterfactual pairs): answer CE + locality",
    "R2_align": "parallel-text middle-layer alignment (InfoNCE, Liu & Niehues 2025 style) + locality",
    "R3_paired": "both worlds: answer CE + unchanged JSD + locality",
    "R4_paired_distill": "R3 + KL to English teacher per world",
    "R5_paired_effect": "R3 + paired-effect Huber loss (full method)",
    "R6_shuffled_effect": "R5 with teacher effects permuted within relation (control)",
    "R7_const_effect": "R5 with per-relation mean teacher effect (control)",
}
OURS = ["R3_paired", "R4_paired_distill", "R5_paired_effect"]
BASELINES = ["R1_single", "R2_align"]
GATE_B = dict(gain_min=8.0, gain_vs_vanilla=15.0, gain_vs_shuffle=5.0, retention_max_drop=2.0, tie_band=3.0)

CAPS = {"profile": 10, "stage1": 115, "stage2": 45, "stage3": 160, "stage4": 690,
        "decisive": 120}   # decisive: final owner decision 28 Dec 23:15 IST (whole session <= 120 billed min)   # billed H200 minutes, hard caps
SHUTDOWN_RESERVE_MIN = 5
BOOT_DRAWS_DEV = 2000
BOOT_DRAWS_FINAL = 10000
GEN_SUBSET = 100                 # changed facts for greedy-generation checks
MAX_NEW_TOKENS = 24
