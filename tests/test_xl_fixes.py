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


# Speed fix: shared-prefix scoring gives the same log-probabilities (and gradients) as the plain path
def _tiny_model(tmp_path):
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REV)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=20,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(cfg).eval()
    return m, tok


def _closed_set(tok):
    from xl.modeling import answer_ids, prompt_ids
    qs = ["In which year was Zorvexa founded?", "Какого цвета логотип Kelmatri?", "Brovanta का शुभंकर कौन सा जानवर है?"]
    labels = ["1987", "red", "Germany", "elephant", "Sankt Petersburg", "नीला", "2004", "красный"]
    P, Cn = [], []
    for k, q in enumerate(qs):
        p = prompt_ids(tok, q, "Answer with only the answer.", "eval", "ctx line" if k == 1 else None)
        for lab in labels[: 3 + 2 * k]:
            P.append(p); Cn.append(answer_ids(tok, lab))
    return P, Cn


def test_shared_prefix_scoring_matches_plain(tmp_path):
    import torch
    from xl.modeling import cont_logprobs, reference_logprob
    m, tok = _tiny_model(tmp_path)
    P, Cn = _closed_set(tok)
    a, na = cont_logprobs(m, P, Cn, tok.pad_token_id, share_prefix=False)
    b, nb = cont_logprobs(m, P, Cn, tok.pad_token_id, batch_tokens=150)   # small budget: several prompt batches
    assert torch.equal(na, nb)
    assert torch.allclose(a, b, atol=2e-4), (a - b).abs().max()
    ref = torch.tensor([reference_logprob(m, p, c) for p, c in zip(P, Cn)])
    assert torch.allclose(b, ref, atol=2e-4)


def test_shared_prefix_with_reader_and_grad(tmp_path):
    import torch
    from xl.modeling import cont_logprobs
    from xl.reader import Reader
    m, tok = _tiny_model(tmp_path)
    for p_ in m.parameters():
        p_.requires_grad_(False)
    P, Cn = _closed_set(tok)
    r = Reader(32, [4, 8, 12, 16], 4, ["ru"], seed=1)
    with torch.no_grad():
        r.U["ru"].normal_(0, 0.5)
    r.attach(m); r.active = "ru"
    grads = []
    for share in (False, True):
        r.zero_grad()
        lp, _ = cont_logprobs(m, P, Cn, tok.pad_token_id, grad=True, share_prefix=share)
        lp.sum().backward()
        grads.append((lp.detach(), r.U["ru"].grad.clone(), r.V["ru"].grad.clone()))
    r.detach()
    (a, ua, va), (b, ub, vb) = grads
    assert torch.allclose(a, b, atol=2e-4)
    assert torch.allclose(ua, ub, atol=1e-4, rtol=1e-3) and torch.allclose(va, vb, atol=1e-4, rtol=1e-3)


def test_shared_prefix_with_lora(tmp_path):
    import torch
    from peft import LoraConfig, get_peft_model
    from xl.modeling import cont_logprobs
    m, tok = _tiny_model(tmp_path)
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False))
    pm.eval()
    P, Cn = _closed_set(tok)
    a, _ = cont_logprobs(pm, P, Cn, tok.pad_token_id, share_prefix=False)
    b, _ = cont_logprobs(pm, P, Cn, tok.pad_token_id)
    assert torch.allclose(a, b, atol=2e-4)


# R4 distillation target is a normalised distribution
def test_teacher_target_is_normalised():
    import math, torch
    per_t = [torch.log_softmax(torch.randn(8) * 5, 0) for _ in range(6)]
    lp = torch.logsumexp(torch.stack(per_t), 0) - math.log(len(per_t))
    assert abs(float(lp.exp().sum()) - 1) < 1e-5
    old = torch.stack(per_t).mean(0)                  # the previous target (log of a geometric mean)
    assert float(old.exp().sum()) < 0.999


# JSD in log space stays finite when a candidate is > 104 nats down in both worlds
def test_jsd_log_space_finite():
    import math, torch
    import torch.nn.functional as F
    la = torch.tensor([0.0, -2.0, -120.0, -1.0], requires_grad=True)
    lb = torch.tensor([-1.0, 0.0, -130.0, -3.0], requires_grad=True)
    lpa, lpb = F.log_softmax(la, 0), F.log_softmax(lb, 0)
    lm = torch.logsumexp(torch.stack([lpa, lpb]), 0) - math.log(2.0)
    js = 0.5 * ((lpa.exp() * (lpa - lm)).sum() + (lpb.exp() * (lpb - lm)).sum())
    js.backward()
    assert torch.isfinite(js) and torch.isfinite(la.grad).all() and torch.isfinite(lb.grad).all()
    pa, pb = F.softmax(la.detach(), 0), F.softmax(lb.detach(), 0); mm = 0.5 * (pa + pb)
    ref = 0.5 * (F.kl_div(mm.log(), pa, reduction="sum") + F.kl_div(mm.log(), pb, reduction="sum"))
    assert torch.isfinite(ref) is not None and abs(float(js) - float(torch.nan_to_num(ref))) < 1e-4 or not torch.isfinite(ref)


# tokenisation is memoised
def test_tokenisation_memoised():
    from xl.modeling import answer_ids, load_tokenizer, prompt_ids
    tok = load_tokenizer()
    calls = {"n": 0}
    orig = tok.__class__.__call__
    def counting(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)
    tok.__class__.__call__ = counting
    try:
        for _ in range(5):
            answer_ids(tok, "Sankt Petersburg-test"); prompt_ids(tok, "Q memo test?", "Answer.", "eval", None)
    finally:
        tok.__class__.__call__ = orig
    assert calls["n"] == 2
    assert answer_ids(tok, "Sankt Petersburg-test") == answer_ids(tok, "Sankt Petersburg-test")


# W1: full fine-tuning states are saved and reloaded in FP32, so 1e-5-scale updates survive (bf16 erased them)
def test_full_state_fp32_round_trip(tmp_path):
    import torch
    from xl.writers import load_state, save_state
    m, tok = _tiny_model(tmp_path)
    m = m.float()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1e-5)                       # an update far below bf16 resolution at weights of size ~0.02-1
    path = str(tmp_path / "full_state")
    save_state("full", m, None, path)
    m2, extra = load_state("full", path, model_id=path)
    assert extra is None
    sd1, sd2 = m.state_dict(), m2.state_dict()
    assert set(sd1) == set(sd2)
    for k in sd1:
        assert sd2[k].dtype == torch.float32, k
        assert torch.equal(sd1[k].cpu(), sd2[k].cpu()), k
    bf = {k: v.to(torch.bfloat16).float() for k, v in sd1.items()}            # the old bf16 save would not round-trip
    assert any(not torch.equal(bf[k], sd1[k]) for k in sd1)


# W2: the vocabulary projection runs in FP32 even under bf16 autocast and with bf16 head weights
def test_head_logprobs_fp32_under_autocast():
    import torch
    import torch.nn.functional as F
    from xl.modeling import _head_logprobs
    torch.manual_seed(0)
    head = torch.nn.Linear(64, 500, bias=False)
    sel, tgt = torch.randn(7, 64), torch.randint(0, 500, (7,))
    ref = F.log_softmax(sel @ head.weight.t(), -1).gather(1, tgt[:, None])[:, 0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = _head_logprobs(head, sel.to(torch.bfloat16).float(), tgt)
    assert out.dtype == torch.float32
    ref_b = F.log_softmax(sel.to(torch.bfloat16).float() @ head.weight.t(), -1).gather(1, tgt[:, None])[:, 0]
    assert torch.allclose(out, ref_b, atol=1e-5)
    head_bf = torch.nn.Linear(64, 500, bias=False).to(torch.bfloat16)
    head_bf.weight.data.copy_(head.weight.data.to(torch.bfloat16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_bf = _head_logprobs(head_bf, sel, tgt)
    ref_w = F.log_softmax(sel @ head_bf.weight.float().t(), -1).gather(1, tgt[:, None])[:, 0]
    assert out_bf.dtype == torch.float32 and torch.allclose(out_bf, ref_w, atol=1e-5)
    assert torch.allclose(out, ref, atol=0.05)


# W3: the COUNTEREXAMPLE flag needs an acquisition-matched adapter writer
def test_counterexample_flag_needs_matched_adapter():
    ok = {"status": "PASS", "reason": "premise holds for this writer"}
    fail = {"status": "FAIL", "reason": "healthy and learned, but no sufficient transfer gap"}
    w = {"lora": ok, "full": ok, "adapter": fail}
    m = {"status": "PASS"}
    flagged = lambda r: any(f.startswith("COUNTEREXAMPLE") for f in r["flags"])
    assert not flagged(G.gate_a(w, m, {"status": "INCOMPLETE"}))
    assert not flagged(G.gate_a(w, m, None))
    r = G.gate_a(w, m, {"status": "PASS"})
    assert r["status"] == "PASS" and flagged(r)


# Owner decision 28 Dec (reporting only): the closed-book gap beyond the supplied-fact gap, entity-clustered
def test_gap_beyond_supplied():
    from xl import metrics as M
    def rows(vals):          # vals: entity -> (A correct, B correct) for one changed fact, one template
        out = []
        for e, (a, b) in vals.items():
            for w, c in (("A", a), ("B", b)):
                out.append({"fact_id": f"D:{e}:sport", "entity": e, "changed": True, "template": 0, "world": w,
                            "correct": c, "correct_norm": c, "pred": "x"})
        return out
    ents = [f"E{i}" for i in range(10)]
    closed_en = rows({e: (True, True) for e in ents})
    closed_l = rows({e: (i < 2, True) for i, e in enumerate(ents)})        # 20% paired
    sup_en = rows({e: (True, True) for e in ents})
    sup_l = rows({e: (i < 9, True) for i, e in enumerate(ents)})           # 90% paired
    r = M.gap_beyond_supplied(closed_en, closed_l, sup_en, sup_l)
    assert abs(r["est"] - 70.0) < 1e-9 and r["n_entities"] == 10 and r["lo"] <= 70.0 <= r["hi"]
    assert abs(M.paired_diff(closed_en, closed_l)["est"] - 80.0) < 1e-9
