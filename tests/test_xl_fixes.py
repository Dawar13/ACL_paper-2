"""Regression tests for the pre-GPU fixes logged in reports/DECISIONS_LOG.md (28 Dec 2026). Model-free and fast.
Run: python -m pytest -q tests/test_xl_fixes.py"""
import json
import os
import sys
import threading

import pytest

from xl import config as C
from xl import control
from xl import gates as G
from xl import stages as S
from xl.control import Ctx, Lock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Env:
    def __init__(self, ctx):
        self.ctx, self.tok, self.assets, self.model_id = ctx, None, None, C.MODEL_ID

    def facts(self, split):
        return []


def _ctx(tmp_path, stage="stage1", cap=60):
    return Ctx(str(tmp_path / "run"), str(tmp_path), stage, cap, True, ROOT)


def _gates(ctx):
    return {k: v.get("status") for k, v in json.load(open(os.path.join(ctx.run_dir, "decisions.json")))["gates"].items()}


def _no_done(run_dir):
    jobs = os.path.join(run_dir, "jobs")
    return not any(os.path.exists(os.path.join(jobs, d, "DONE.json")) for d in (os.listdir(jobs) if os.path.isdir(jobs) else []))


# F1: a time cap during the world-A search or the world-B replay records Gate A INCOMPLETE (it used to crash: KeyError 'gate')
def test_writer_time_cap_world_A_records_gate_A_incomplete(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(S, "parent_eval", lambda env: {"facts": {}, "conflict": {}})
    monkeypatch.setattr(S, "_search_A", lambda *a, **k: {"status": "time_cap", "records": []})
    S.stage_writers(_Env(ctx), ["lora", "full"])
    assert _gates(ctx)["A"] == "INCOMPLETE"


def test_writer_time_cap_world_B_records_gate_A_incomplete(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(S, "parent_eval", lambda env: {"facts": {}, "conflict": {}})
    monkeypatch.setattr(S, "_search_A", lambda *a, **k: {"status": "ok", "selected": {"step": 10, "path": "x"}, "records": []})
    monkeypatch.setattr(S, "train_writer", lambda *a, **k: {"status": "time_cap"})
    S.stage_writers(_Env(ctx), ["lora", "full"])
    assert _gates(ctx)["A"] == "INCOMPLETE"
    assert _no_done(ctx.run_dir)


# F7: an incomplete adapter (Stage 2) keeps the two-writer PASS but says so in scope and flags
def test_gate_a_flags_incomplete_adapter():
    ok = {"status": "PASS", "reason": "premise holds for this writer"}
    g = G.gate_a({"lora": ok, "full": ok, "adapter": {"status": "INCOMPLETE", "reason": "time cap"}}, {"status": "PASS"})
    assert g["status"] == "PASS" and g["scope"] == "two-writer (adapter INCOMPLETE)" and g["flags"]


# F3: a Stage 3 state cut by the time cap is not loaded and not marked DONE
def test_build_states_time_cap_not_done(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, "stage3")
    monkeypatch.setattr(S, "train_writer", lambda *a, **k: {"status": "time_cap"})
    monkeypatch.setattr(S, "load_state", lambda *a, **k: pytest.fail("must not load an unfinished state"))
    assert S.build_states(_Env(ctx), "lora", ["C1"], {"lr": 2e-4, "step": 10}, {}) == {}
    assert _no_done(ctx.run_dir)


def test_build_states_nonfinite_is_unverified_not_loaded(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, "stage3")
    monkeypatch.setattr(S, "train_writer", lambda *a, **k: {"status": "nonfinite"})
    monkeypatch.setattr(S, "load_state", lambda *a, **k: pytest.fail("must not load a nonfinite state"))
    out = S.build_states(_Env(ctx), "lora", ["C1"], {"lr": 2e-4, "step": 10}, {})
    assert out["C1A"]["verify"]["ok"] is False and out["C1B"]["verify"]["ok"] is False


# F4 + F2: a reader cut by the time cap is not marked DONE, and Stage 3 records Gate B INCOMPLETE
def test_stage3_reader_time_cap_not_done_and_gate_b_incomplete(tmp_path, monkeypatch):
    import xl.reader as R
    ctx = _ctx(tmp_path, "stage3")
    G.write_decisions(ctx.run_dir, "A", {"status": "PASS"})
    ctx.save("recipes.json", {"lora": {"lr": 2e-4, "step": 10}, "full": {"lr": 1e-5, "step": 10}})
    ok = {"verify": {"ok": True, "problems": []}, "path": "x"}
    monkeypatch.setattr(S, "parent_eval", lambda env: {})
    monkeypatch.setattr(S, "build_states", lambda env, kind, splits, recipe, parent: {f"{s}{w}": ok for s in splits for w in "AB"})
    monkeypatch.setattr(S, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(S, "_debug_overfit", lambda *a, **k: {"status": "PASS"})
    monkeypatch.setattr(S, "_select_on_V", lambda *a, **k: pytest.fail("a time-capped reader must not be selected"))
    monkeypatch.setattr(R, "LoraBank", lambda *a, **k: object())
    monkeypatch.setattr(R, "teacher_cache", lambda *a, **k: {})
    monkeypatch.setattr(R, "sigma_scales", lambda *a, **k: {})
    monkeypatch.setattr(R, "train_reader", lambda *a, **k: {"status": "time_cap"})
    gb = S.stage3(_Env(ctx))
    assert gb["status"] == "INCOMPLETE" and _gates(ctx)["B"] == "INCOMPLETE"
    assert _no_done(ctx.run_dir)


# F6 + F2: the watchdog fires at the cap, writes the stage's own gate as INCOMPLETE and removes the lock
def test_watchdog_hard_cap_writes_stage_gate(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, "stage2", cap=0.0)
    open(os.path.join(ctx.run_dir, "LOCK"), "w").write("{}")
    fired = threading.Event()
    real_sleep = control.time.sleep
    monkeypatch.setattr(control.time, "sleep", lambda s: real_sleep(0.01))
    monkeypatch.setattr(control.os, "_exit", lambda code: (fired.set(), sys.exit()))
    ctx.start_watchdog()
    assert fired.wait(5), "watchdog did not fire at the cap"
    g = _gates(ctx)
    assert g["A"] == "INCOMPLETE" and g["stage2_watchdog"] == "INCOMPLETE"
    assert not os.path.exists(os.path.join(ctx.run_dir, "LOCK"))


# F11: an empty or corrupt lock (process killed mid-write) is stale, not a crash
def test_corrupt_lock_is_stale(tmp_path):
    p = tmp_path / "LOCK"
    p.write_text("")
    with Lock(str(p)):
        assert json.load(open(p))["pid"] == os.getpid()


# F2 + F8 + F14: stage exit codes carry the gate status; Stage 2 needs Gate A PASS; --max-minutes must be > 0
def _run_stage(tmp_path, monkeypatch, argv, gate_status="PASS"):
    import xl.report as REP
    import xl.run as RUN
    d = tmp_path / "data"; d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text("{}")
    monkeypatch.setattr(S, "Env", lambda ctx, model_id=None: _Env(ctx))
    monkeypatch.setattr(S, "stage_writers", lambda env, kinds: {"gate_A": {"status": gate_status}})
    monkeypatch.setattr(REP, "write_report", lambda run: None)
    monkeypatch.setattr(sys, "argv", ["xl.run"] + argv + ["--data", str(d), "--run", str(tmp_path / "run"), "--allow-cpu"])
    with pytest.raises(SystemExit) as e:
        RUN.main()
    return e.value.code


def test_stage_exit_code_follows_gate(tmp_path, monkeypatch):
    assert _run_stage(tmp_path, monkeypatch, ["stage1", "--max-minutes", "5", "--execute"], "PASS") == 0
    assert _run_stage(tmp_path / "b", monkeypatch, ["stage1", "--max-minutes", "5", "--execute"], "FAIL") == 2


def test_stage2_blocked_unless_gate_a_pass(tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    G.write_decisions(str(tmp_path / "run"), "A", {"status": "FAIL"})
    code = _run_stage(tmp_path, monkeypatch, ["stage2", "--max-minutes", "5", "--execute"])
    assert isinstance(code, str) and "Stage 2 blocked" in code


def test_max_minutes_must_be_positive(tmp_path, monkeypatch):
    code = _run_stage(tmp_path, monkeypatch, ["stage1", "--max-minutes", "0", "--execute"])
    assert isinstance(code, str) and "must be > 0" in code


# F9: profile enforces its own cap
def test_profile_requires_cap(tmp_path, monkeypatch):
    import xl.run as RUN
    monkeypatch.setattr(sys, "argv", ["xl.run", "profile", "--execute", "--run", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        RUN.main()
    assert "max-minutes" in str(e.value.code)


# F12: the default model loads at the protocol's frozen revision
def test_default_model_revision_pinned():
    from xl.modeling import _pinned
    assert _pinned(C.MODEL_ID) == C.MODEL_REV and _pinned("some/test-model") is None


# F13: Belebele QA batches are disjoint by passage and aligned across languages
def test_belebele_batches_disjoint_by_passage():
    data = os.path.join(ROOT, "data")
    if not all(os.path.exists(os.path.join(data, f"belebele_{l}.jsonl")) for l in C.LANGS):
        pytest.skip("Belebele cache not present (run prepare)")
    from xl.health import belebele_sets
    S_ = belebele_sets(data)
    groups = ("alarm", "dec", "dec2", "final")
    for l, s in S_.items():
        P = {g: {q["link"] for q in s[f"{g}_qa"]} for g in groups}
        assert all(not (P[a] & P[b]) for i, a in enumerate(groups) for b in groups[i + 1:]), l
        assert len(s["dec_qa"]) == 200 and len(s["final_qa"]) == 200 and len(s["alarm_qa"]) == 32 and len(s["dec2_qa"]) >= 200
        key = lambda x, g: [(q["link"], q["question_number"]) for q in x[f"{g}_qa"]]
        assert all(key(s, g) == key(S_["en"], g) for g in groups)
