"""Regression (Rung 1, 30 Dec): CTW-LoRA raised "expected mat1 and mat2 to have the same dtype" on bf16 GPU models,
because the keep KL used the bf16 vocabulary head. The laptop loads float32, so this test forces a bf16 model."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_xl import tiny  # noqa: E402,F401  (fixture used by env)
from test_xl_rpw import DATA, env  # noqa: E402,F401  (fixture)


def test_concept_lora_bf16_step_finite(env, monkeypatch):  # noqa: F811
    from xl import ctw_train as CTT
    from xl import modeling as MD
    from xl import phase1b as P
    from xl import rpw as R
    m, tok, A, F, mid = env
    real = MD.load_model
    monkeypatch.setattr(MD, "load_model", lambda model_id, **kw: real(model_id, dtype=torch.bfloat16))
    rels = list(R.RELATIONS)
    sem = {r: sorted({f["answer_A"] for f in F if f["relation"] == r} | {f["answer_B"] for f in F if f["relation"] == r})
           for r in rels}
    d, K = m.config.hidden_size, max(len(v) for v in sem.values())
    g = torch.Generator().manual_seed(0)
    Cm = torch.randn(len(rels), K, d, generator=g)
    valid = torch.zeros(len(rels), K, dtype=torch.bool)
    for i, r in enumerate(rels):
        valid[i, :len(sem[r])] = True
    lg = CTT.train_concept_lora(mid, tok, F[:8], "A", "P1", 4, 3, Cm, valid, torch.zeros(d), rels, sem,
                                P.kl_texts(DATA), None, steps=2)
    assert lg["status"] in ("ok", "smoke"), lg.get("status")
    assert lg["trace"] and all(torch.isfinite(torch.tensor([t["task"], t["kl_keep"]])).all() for t in lg["trace"])
