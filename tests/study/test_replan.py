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


def test_c2_train_fills_reference_from_parent(monkeypatch, tmp_path):
    """R5 regression: _c2_pre's cache must be filled while S["m"] is the parent, not inside the trained adapter."""
    import contextlib
    import scripts.study_jobs as J
    seen = []
    monkeypatch.setitem(J._CACHE, "c2pre", {})
    monkeypatch.setattr(J, "_prep", lambda Rn, S: None)
    monkeypatch.setattr(J, "_bmike", lambda S: [{"case_id": 1, "prompt": {"en": "q"}, "locality": {}}])
    monkeypatch.setattr(J, "_blangs", lambda S: ["en"])
    monkeypatch.setattr(J, "_c2_facts", lambda recs, tl: [])
    monkeypatch.setattr(J, "_gen", lambda S, prompts, max_new=24: [S["m"]] * len(prompts))
    monkeypatch.setattr(J.B, "build_prompt", lambda S, q, i: q)
    monkeypatch.setattr(J, "_free", lambda: None)
    monkeypatch.setattr(J.T, "train_arm", lambda *a, **k: {"path": "adapter", "status": "ok", "log": {}})

    @contextlib.contextmanager
    def use(S, path, kind=None):
        old, S["m"] = S["m"], "TRAINED"
        try:
            yield type("M", (), {"disable_adapter": None})()
        finally:
            S["m"] = old
    monkeypatch.setattr(J, "_use", use)
    monkeypatch.setattr(J, "_c2_eval", lambda Rn, S, recs, langs, tag, context=None:
                        seen.append(J._c2_pre(Rn, S, recs, langs)) or {})
    monkeypatch.setattr(J, "_prose", lambda *a, **k: {})
    monkeypatch.setattr(J, "_c2_loc_pre", lambda S, recs, langs: {})
    monkeypatch.setattr(J, "_loc_official", lambda S, recs, langs: {})
    Rn = type("Rn", (), {"dir": str(tmp_path), "out": {"sha256": {}}})()
    S = {"key": "x", "m": "PARENT", "facts": {}, "dump": lambda *a, **k: None}
    J.s_c2_train("x", "FT-EN")(Rn, S)
    assert seen and set(seen[0].values()) == {"PARENT"}


def test_loc_official_teacher_forced_argmax(monkeypatch):
    """R4: the official locality answer is the argmax at the answer positions of prompt + ' ' + answer (raw text)."""
    import torch
    import scripts.study_jobs as J

    class Tok:
        pad_token_id = 0
        def __call__(self, s):
            return {"input_ids": [1] + [ord(c) % 50 + 2 for c in s]}
        def decode(self, ids, skip_special_tokens=True):
            return ",".join(map(str, ids))

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
        def forward(self, input_ids, attention_mask):
            # predicts the next input token exactly (teacher-forced copy model)
            nxt = torch.roll(input_ids, -1, dims=1)
            return type("O", (), {"logits": torch.nn.functional.one_hot(nxt, 60).float()})()
    rec = {"case_id": 7, "locality": {"en": [{"prompt": "ab", "answer": "cd"}]}}
    out = J._loc_official({"tok": Tok(), "m": M()}, [rec], ["en"])
    tok = Tok()
    full = tok("ab cd")["input_ids"]
    assert out[(7, "en")] == ",".join(map(str, full[len(tok("ab")["input_ids"]):]))
