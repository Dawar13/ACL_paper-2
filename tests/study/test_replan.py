"""Regression tests for the 31 Dec re-plan fixes: OOM retry in score_items, Mistral end-of-turn, controller resume."""
import json
import os
import sys
import types

import torch

from xl import modeling
from xl.study import battery as B

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))


def test_score_items_retries_on_oom(monkeypatch):
    calls = []

    def fake(model, prompts, conts, pad, batch_tokens=60000, share_prefix=True):
        calls.append(batch_tokens)
        if batch_tokens > 20000:
            raise torch.cuda.OutOfMemoryError("fake")
        return torch.tensor([float(-len(c)) for c in conts]), torch.tensor([len(c) for c in conts])

    monkeypatch.setattr(B, "cont_logprobs", fake)
    logs = []
    S = {"m": None, "pad": 0, "log": logs.append}
    items = [{"prompt": [1, 2], "cands": [[3], [4, 5]]}, {"prompt": [1, 2], "cands": [[6, 7, 8]]}]
    lp, nt = B.score_items(S, items)
    assert calls == [60000, 15000]
    assert lp[0, 1].item() == -2.0 and lp[1, 0].item() == -3.0 and nt[1, 0].item() == 3
    assert logs and "15000" in logs[0]


def test_im_end_falls_back_to_eos():
    class Tok:
        unk_token_id, eos_token_id = 0, 2

        def convert_tokens_to_ids(self, t):
            return self.unk_token_id

    assert modeling.im_end_id(Tok()) == 2


def test_resume_keeps_states_and_skips_done(tmp_path):
    import study_vm as V
    old = {"started": "x", "steps": {"a": {"status": "done"}, "b": {"status": "error: X"}},
           "states": {"q7": {"T1": {"P1A": {"path": "p"}}}}, "unit_minutes": 6.3, "timeline": []}
    f = tmp_path / "old.json"
    f.write_text(json.dumps(old))
    a = types.SimpleNamespace(run=str(tmp_path), vm="t", max_minutes=50, resume=str(f), tiny=None, only=None)
    Rn = V.Run(a)
    ran = []
    mk = lambda n, cut=None: V.Step(n, lambda Rn, S, n=n: ran.append(n) or {}, est=1, cut=cut)
    V.run_steps(Rn, [mk("a"), mk("b"), mk("c", cut=10)], sessions=None)
    assert ran == ["b", "c"]
    assert Rn.out["states"]["q7"]["T1"]["P1A"]["path"] == "p" and Rn.out["unit_minutes"] == 6.3
