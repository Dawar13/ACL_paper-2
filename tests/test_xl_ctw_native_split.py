"""Regression (DECISIONS_LOG 30 Dec 15:10): with fewer than 300 kept native facts the Rung 1 split is 1/3 dev, 2/3 test,
so the test split is never empty when facts exist; at the cap it stays 100 / 200."""
import importlib.util
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


def _r1():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    spec = importlib.util.spec_from_file_location("xl_ctw_r1", os.path.join(ROOT, "scripts", "xl_ctw_r1.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_native_split():
    ns = _r1().native_split
    s = ns(list(range(59)))
    assert len(s["dev"]) == 19 and len(s["test"]) == 40 and s["dev"] + s["test"] == list(range(59))
    s = ns(list(range(154)))
    assert (len(s["dev"]), len(s["test"])) == (51, 103)
    s = ns(list(range(300)))
    assert (len(s["dev"]), len(s["test"])) == (100, 200)


def test_run_arm_saves_editor_info(tmp_path, monkeypatch):
    """Regression (dry run 30 Dec): editor states yield a Dose object in info; the saved r1.json must stay valid JSON."""
    import contextlib
    import json
    import types
    r1 = _r1()

    class Dose:                                         # stand-in for xl.editors.Dose
        pass

    rn = types.SimpleNamespace(out={"arms": {}}, dir=str(tmp_path), chk=lambda m: None, mark=lambda s: None)
    rn.save = lambda: r1.Run.save(rn)
    monkeypatch.setattr(r1, "eval_state", lambda *a: {"en_acc": 1.0})
    monkeypatch.setattr(r1, "summarize_arm", lambda S, arm: {"obj": Dose()})

    @contextlib.contextmanager
    def make(split, world):
        yield None, contextlib.nullcontext, {"dose": Dose(), "delta_sha256": "ab", "n": 3}
    r1.run_arm(rn, {"state_min": {}}, "MEMIT", make, lambda: 0.0, states=(("P1", "A"),))
    assert rn.out["arms"]["MEMIT"]["states"]["P1A"]["info"] == {"delta_sha256": "ab", "n": 3}
    rn.save()
    d = json.load(open(tmp_path / "r1.json", encoding="utf-8"))
    assert d["arms"]["MEMIT"]["summary"]["obj"] == "<Dose>"


def test_covs_union_and_projection_cache(tmp_path, monkeypatch):
    """Regression (dry run 30 Dec): covariance is computed once for the union of all bands (a later arm on another
    band raised KeyError), and the AlphaEdit projection cache must not overwrite S["P"] (the fact list)."""
    import types
    import torch
    r1 = _r1()
    seen = {}

    def fake_stats(model, tok, layers_, **kw):
        seen["layers"] = list(layers_)
        return {l: torch.eye(3) for l in layers_}
    monkeypatch.setattr(r1.E, "layer_stats", fake_stats)
    monkeypatch.setattr(r1.E, "save_stats", lambda *a, **k: None)
    monkeypatch.setattr(r1, "wiki_texts", lambda Rn, n: None)
    monkeypatch.setattr(r1, "cov_maxlen", lambda m: 4096)
    rn = types.SimpleNamespace(dir=str(tmp_path), out={}, mark=lambda s: None,
                               a=types.SimpleNamespace(job="r1_q7_edit"))
    S = {"m": None, "tok": None, "cov_n": 10, "cov_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8]}
    C = r1.covs(rn, S, [4, 5, 6, 7, 8])
    assert seen["layers"] == list(range(9)) and set(C) == set(range(9))
    assert set(r1.covs(rn, S, [0, 1, 2, 3, 4])) == set(range(9))          # second band served from the same stats
    src = open(r1.__file__, encoding="utf-8").read()
    assert 'S["P"] = {l: E.alphaedit_projection' not in src and 'S.setdefault("alpha_proj"' in src


def test_ft_train_runs_under_train_attention(monkeypatch, tmp_path):
    """Regression (Rung 1, 30 Dec, r1-q7-base): TT (and FT) trained without train_attention(), the cuDNN-NaN fix that
    the W0 regeneration uses; TT on Qwen-7B hit a non-finite loss at step 3. Training must run inside the context."""
    import contextlib
    import types
    import xl.writers as W
    r1 = _r1()
    state = {"inside": False, "seen": None}

    @contextlib.contextmanager
    def fake_ta():
        state["inside"] = True
        try:
            yield
        finally:
            state["inside"] = False

    def fake_tw(*a, **k):
        state["seen"] = state["inside"]
        return {"status": "nonfinite"}
    monkeypatch.setattr(r1, "train_attention", fake_ta)
    monkeypatch.setattr(W, "train_writer", fake_tw)
    S = {"P": [{"split": "P1"}], "tok": None, "A": None, "dry_steps": 2, "mid": "x"}
    rn = types.SimpleNamespace(left=lambda: 99)
    r1.ft_train(rn, S, 150)("P1", "A", str(tmp_path / "s"))
    assert state["seen"] is True


def test_cov_maxlen_capped_for_llama():
    """r1-l8-edit OOM (30 Dec 17:50): Llama-3.1's EasyEdit maxlen is 131072; the covariance pass caps it at 4096,
    EasyEdit's own value for Qwen and Mistral, and leaves Qwen at 4096."""
    import types
    r1 = _r1()
    llama = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=131072, model_type="llama"))
    qwen = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=32768, model_type="qwen2"))
    old = r1.E.base_lm
    r1.E.base_lm = lambda m: m
    try:
        assert r1.E.stats_maxlen(llama.config) == 131072
        assert r1.cov_maxlen(llama) == 4096
        assert r1.cov_maxlen(qwen) == 4096
    finally:
        r1.E.base_lm = old
