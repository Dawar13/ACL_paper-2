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
