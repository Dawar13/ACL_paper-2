"""CPU tests for the decisive run (final owner decision, 28 Dec 23:15 IST): the pre-declared verdict and lock rules,
and the real code path end to end with a tiny random model. Run: python -m pytest -q tests/test_xl_decisive.py"""
import json
import os

import pytest

from xl import config as C
from test_xl import tiny  # noqa: F401  (session fixture: tiny random Qwen2 + real tokenizer)
from xl import decisive as XD_

ENTS = [f"E{i}" for i in range(60)]


def _rows(lang, frac, ents=ENTS):
    """Both worlds, two facts per entity (one changed, one unchanged), one template; the first frac share of
    entities answers correctly in both worlds."""
    n_ok = int(round(frac * len(ents)))
    out = []
    for i, e in enumerate(ents):
        for j, ch in enumerate((True, False)):
            for w in "AB":
                ok = i < n_ok
                out.append({"entity": e, "fact_id": f"{e}_{j}", "changed": ch, "template": 0, "world": w, "q_lang": lang,
                            "correct": ok, "correct_norm": ok, "pred": f"{w}{ok}" if ch else f"{ok}"})
    return out


def _prem(closed, supplied):
    return XD_.premise_verdict({"closed": {l: _rows(l, f) for l, f in closed.items()},
                                "supplied": {l: _rows(l, f) for l, f in supplied.items()}})


CLOSED = dict(en=0.9, de=0.5, ru=0.2, hi=0.2)
SUPPLIED = dict(en=1.0, de=1.0, ru=0.95, hi=0.95)


def test_premise_go():
    v = _prem(CLOSED, SUPPLIED)
    assert v["verdict"] == "GO", v["checks"]
    # (90 - 20) - (100 - 95) = 65 points beyond the evaluation's own loss
    assert v["excess_gap"]["ru"]["est"] == pytest.approx(65.0, abs=0.01)
    assert v["closed_gap"]["hi"]["est"] == pytest.approx(70.0, abs=0.01)


def test_premise_no_verdict_cases():
    v = _prem(dict(CLOSED, hi=0.75), SUPPLIED)                 # HI excess gap (90-75)-(5) = 10 < 20
    assert v["verdict"] == "no verdict" and v["checks"]["excess_gap"] == {"ru": True, "hi": False}
    v = _prem(CLOSED, dict(SUPPLIED, hi=0.85))                  # HI supplied fact 85 < 90 in both worlds
    assert v["verdict"] == "no verdict" and not v["checks"]["supplied_floor"]["hi/acc_A"]
    v = _prem(CLOSED, dict(SUPPLIED, de=0.5))                   # DE is a comparison only: never blocks
    assert v["verdict"] == "GO"


def _method_res(ours_f, base_f, none_f, ctx_drop=1.0, ppl_r=1.05, lang_override=None):
    rows = {"R0_none": {}, "R1_single": {}, "R2_align": {}, "R3_paired": {}, "R5_paired_effect": {}}
    for l in ("ru", "hi"):
        o = (lang_override or {}).get(l, ours_f)
        rows["R0_none"][l] = _rows(l, none_f)
        rows["R1_single"][l] = _rows(l, base_f)
        rows["R2_align"][l] = _rows(l, base_f - 0.05)
        rows["R3_paired"][l] = _rows(l, o)
        rows["R5_paired_effect"][l] = _rows(l, o - 0.05)
    ret = {a: {l: {"ctx_drop_vs_no_reader": ctx_drop, "ppl_ratio_vs_parent": ppl_r} for l in ("ru", "hi")} for a in rows}
    return {"rows": rows, "retention": ret}


def test_method_go_and_each_failing_condition():
    v = XD_.method_verdict(_method_res(0.6, 0.4, 0.2), "R3_paired", "R1_single", ["ru", "hi"])
    assert v["verdict"] == "GO", v["checks"]
    assert v["contrasts"]["ours_vs_base"]["est"] == pytest.approx(20.0, abs=0.01)
    cases = [_method_res(0.45, 0.4, 0.2),                                   # ours - baseline 5 < 8
             _method_res(0.5, 0.4, 0.4),                                    # ours - no reader 10 < 15
             _method_res(0.6, 0.4, 0.2, lang_override={"ru": 0.35, "hi": 0.85}),   # average 20, negative in RU
             _method_res(0.6, 0.4, 0.2, ctx_drop=2.5),                      # supplied-fact drop > 2 with the reader on
             _method_res(0.6, 0.4, 0.2, ppl_r=1.11)]                        # perplexity > x1.10 vs the parent
    for res in cases:
        assert XD_.method_verdict(res, "R3_paired", "R1_single", ["ru", "hi"])["verdict"] == "no verdict"


def test_lock_rule_ties_and_order():
    v = {"R1_single": 15, "R2_align": 15, "R3_paired": 35, "R5_paired_effect": 35}
    assert XD_.lock_choice(v.get) == ("R3_paired", "R1_single")          # exact ties go to R3 and R1
    v.update(R5_paired_effect=35.5, R2_align=15.5)
    assert XD_.lock_choice(v.get) == ("R5_paired_effect", "R2_align")
    assert XD_.ARMS == ["R1_single", "R2_align", "R3_paired", "R5_paired_effect"]


def test_decisive_end_to_end_on_cpu(tiny, tmp_path, monkeypatch):
    """The real decisive code path with a tiny random model and tiny splits. The random model cannot learn; the test
    checks the run completes cleanly, writes complete files, locks before P evaluation, and resumes from DONE jobs."""
    from xl import data as XD
    from xl.control import Ctx
    from xl.stages import Env
    from test_xl import _fake_belebele
    monkeypatch.setattr(C, "SPLITS", {"FX": 2, "D": 6, "C1": 8, "C2": 8, "C3": 8, "C4": 8, "V": 2, "P1": 2, "P2": 2,
                                      "T1": 2, "T2": 2, "T3": 2, "SEL": 2, "CONF": 2})
    monkeypatch.setattr(C, "READER", {**C.READER, "steps": 4, "save": [2, 4], "debug_items": 8, "debug_steps": 3,
                                      "debug_min_paired": 0.0})
    monkeypatch.setattr(XD_, "RECIPE", {"lr": 2e-4, "step": 2})
    monkeypatch.setattr(XD_, "SMOKE_STEPS", 2)
    data = tmp_path / "data"
    XD.build_splits(str(data))
    _fake_belebele(str(data))
    json.dump({l: [[f"en {i}", f"{l} {i}"] for i in range(20)] for l in ("de", "ru", "hi")}, open(data / "parallel.json", "w"))
    json.dump({l: [f"{l} background text {i}" for i in range(20)] for l in ("de", "ru", "hi")}, open(data / "background.json", "w"))
    run = tmp_path / "run"
    ctx = Ctx(str(run), str(data), "decisive", 60, True, os.path.dirname(os.path.dirname(__file__)))
    env = Env(ctx, assets=XD.fixture_assets(), tok=tiny[1], model_id=tiny[0])
    out = XD_.decisive(env, calib=["C1", "C2", "C3"])
    assert out["status"] in ("DONE", "FAIL"), out
    prem = json.load(open(run / "decisive_premise.json"))
    assert set(prem["closed"]) == set(C.LANGS) and set(prem["supplied"]) == set(C.LANGS)
    assert set(prem["excess_gap"]) == {"de", "ru", "hi"}
    assert prem["verdict"] in ("GO", "no verdict")
    assert os.path.exists(run / "DECISIVE_REPORT.md")
    d = json.load(open(run / "decisive.json"))
    assert set(d["states"]) == {f"{s}{w}" for s in ("P1", "P2", "V", "C1", "C2", "C3") for w in "AB"}
    if out["status"] == "DONE":
        locked = json.load(open(run / "decisive_locked.json"))
        assert locked["ours"] in XD_.OURS and locked["best_baseline"] in XD_.BASE
        assert locked["locked_at"] <= d["evaluated_at"]
        assert set(d["method_metrics"]) == {"R0_none", *XD_.ARMS}
        assert d["method"]["verdict"] in ("GO", "no verdict")
        preds = [json.loads(l) for l in open(run / "decisive_predictions.jsonl", encoding="utf-8")]
        assert {p["reader"] for p in preds} == {"R0_none", *XD_.ARMS}
    else:
        assert "debug overfit" in out["reason"]
    out2 = XD_.decisive(env, calib=["C1", "C2", "C3"])                   # resume: DONE jobs reused, same outcome
    assert out2["status"] == out["status"]
    if out["status"] == "DONE":                                          # method-only rerun (29 Dec): reuse states + premise
        before = {n: open(run / n, "rb").read() for n in ("decisive.json", "decisive_premise.json", "decisive_locked.json")}
        out3 = XD_.decisive(env, calib=["C1", "C2", "C3"], reuse=ctx.code)
        assert out3["status"] == "DONE", out3
        assert out3["premise_source"].startswith("first decisive session")
        assert out3["premise"]["excess_gap"] == prem["excess_gap"]
        assert {n: open(run / n, "rb").read() for n in before} == before          # first session never overwritten
        assert os.path.exists(run / "decisive_method.json") and os.path.exists(run / "DECISIVE_METHOD_REPORT.md")
        assert all(v["status"] == "ok" for v in out3.get("smoke", {}).values())
