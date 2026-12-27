"""CPU tests for protocol v2 (real Qwen tokenizer, tiny random Qwen2 model). Run: python -m pytest -q tests/test_xl.py"""
import json
import os
import random

import pytest
import torch

from xl import config as C


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=17,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(cfg)
    d = tmp_path_factory.mktemp("tiny")
    m.save_pretrained(d); tok.save_pretrained(d)
    return str(d), tok


@pytest.fixture()
def model(tiny):
    from xl.modeling import load_model
    return load_model(tiny[0], dtype=torch.float32)


def test_splits_invariants(tmp_path):
    from xl.data import build_splits, check_splits, load_facts
    m1 = build_splits(str(tmp_path / "a"))
    m2 = build_splits(str(tmp_path / "b"))
    assert m1["file_sha256"] == m2["file_sha256"], "split building must be deterministic"
    rows = load_facts(str(tmp_path / "a" / "facts_v2.jsonl"))
    check_splits(rows)
    assert sum(1 for r in rows if r["split"] == "D") == 400
    assert all(len(r["questions_en"]) == 6 and len(r["questions_en_heldout"]) == 2 for r in rows)
    assert max(v["max_jaccard"] for v in m1["leakage"].values()) < 0.7  # relation nouns (logo, colour) are necessarily shared
    assert all(v["derangement_fallbacks"] == 0 for k, v in m1["splits"].items() if k != "FX")


def test_boundary_tokenisation(tiny):
    from xl.modeling import boundary_ok, prompt_ids
    tok = tiny[1]
    p = prompt_ids(tok, "Which country?", "Answer briefly.", "eval")
    for lab in ["France", "ice hockey", "1987", "Франция", "फ़्रांस", "Frankreich", "ठीक है"]:
        assert boundary_ok(tok, p, lab), lab


def test_scorer_matches_unbatched_reference(model, tiny):
    from xl.modeling import answer_ids, cont_logprobs, prompt_ids, reference_logprob
    tok = tiny[1]
    prompts = [prompt_ids(tok, q, "Answer.", w) for q, w in (("Where is X?", "eval"), ("Что такое Y? Очень длинный вопрос здесь", "train"),
                                                               ("क्या है?", "eval"))]
    labels = ["Paris", "ice hockey", "Москва", "मुंबई", "1999"]
    P, Cn, ref = [], [], []
    for p in prompts:
        for l in labels:
            a = answer_ids(tok, l)
            P.append(p); Cn.append(a); ref.append(reference_logprob(model, p, a))
    lp, nt = cont_logprobs(model, P, Cn, tok.pad_token_id, batch_tokens=200)
    assert torch.allclose(lp, torch.tensor(ref), atol=2e-4), (lp, ref)
    lp1, _ = cont_logprobs(model, P[:1], Cn[:1], tok.pad_token_id)       # alone vs in a padded batch
    assert abs(float(lp1[0]) - float(lp[0])) < 2e-4
    assert nt.tolist() == [len(c) for c in Cn]


def test_ppl_matches_independent_fp32(model, tiny):
    from xl.health import ppl
    tok = tiny[1]
    docs = ["The quick brown fox jumps over the lazy dog.", "Москва — столица России.", "यह एक छोटा वाक्य है।"]
    r = ppl(model, tok, docs)
    tot, n = 0.0, 0
    for d in docs:
        ids = torch.tensor([tok(d, add_special_tokens=False)["input_ids"]])
        with torch.no_grad():
            lg = model(input_ids=ids).logits[0, :-1].float()
        tot += float(torch.nn.functional.cross_entropy(lg, ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
    assert n == r["ntok"]
    assert abs(r["nll"] - tot) / tot < 1e-5


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def _params_sum(model):
    return sum(float(p.double().sum()) for p in model.parameters())


def test_reader_identity_gradients_and_frozen_backbone(model, tiny):
    from xl.reader import Reader
    from xl.modeling import cont_logprobs
    tok = tiny[1]
    ids = torch.tensor([tok("hello world, test", add_special_tokens=False)["input_ids"]])
    base = _logits(model, ids)
    before = _params_sum(model)
    r = Reader(32, C.READER["sites"], 4, ["ru"], seed=1)
    r.attach(model)
    r.active = "ru"
    assert torch.allclose(_logits(model, ids), base, atol=1e-6), "zero-init reader must be the identity"
    opt = torch.optim.AdamW(r.parameters(), lr=1e-2)
    g = []
    for _ in range(3):
        lp, nt = cont_logprobs(model, [ids[0].tolist()[:2]], [ids[0].tolist()[2:]], tok.pad_token_id, grad=True)
        loss = -lp.sum()
        opt.zero_grad(); loss.backward()
        g.append((float(r.U["ru"].grad.norm()), float(r.V["ru"].grad.norm())))
        opt.step()
    assert g[0][0] > 0 and g[0][1] == 0 and g[1][1] > 0, g
    assert not torch.allclose(_logits(model, ids), base), "trained reader must change outputs"
    r.active = None
    assert torch.allclose(_logits(model, ids), base, atol=1e-6), "inactive reader must be the identity"
    assert abs(_params_sum(model) - before) < 1e-9, "backbone must stay frozen"
    r.detach()


def test_lora_state_swap_ABA(tiny):
    from peft import LoraConfig, get_peft_model
    from xl.modeling import load_model
    tok = tiny[1]
    m = load_model(tiny[0], dtype=torch.float32)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    pm = get_peft_model(m, cfg, adapter_name="A")
    pm.add_adapter("B", cfg)
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    ids = torch.tensor([tok("a b c d", add_special_tokens=False)["input_ids"]])
    pm.set_adapter("A"); la = _logits(pm, ids)
    pm.set_adapter("B"); lb = _logits(pm, ids)
    pm.set_adapter("A"); la2 = _logits(pm, ids)
    assert not torch.allclose(la, lb)
    assert torch.allclose(la, la2, atol=1e-6)


def test_bottleneck_adapter_identity_and_roundtrip(tiny, tmp_path):
    from xl.writers import make_trainable, save_state, load_state
    tok = tiny[1]
    ids = torch.tensor([tok("x y z", add_special_tokens=False)["input_ids"]])
    from xl.modeling import load_model
    base = _logits(load_model(tiny[0], dtype=torch.float32), ids)
    m, ad = make_trainable("adapter", C.WRITERS["adapter"], 0, tiny[0])
    assert torch.allclose(_logits(m, ids).float(), base, atol=1e-5)
    with torch.no_grad():
        for u in ad.up:
            u.weight.normal_(std=0.1)
    l1 = _logits(m, ids)
    save_state("adapter", m, ad, str(tmp_path / "ad"))
    m2, ad2 = load_state("adapter", str(tmp_path / "ad"), tiny[0])
    assert torch.allclose(_logits(m2, ids), l1, atol=1e-5)


def test_effect_zero_for_identical_states_and_sign_flip(model, tiny):
    from xl.data import fixture_assets
    from xl.reader import _student_scores
    from xl.modeling import prompt_ids
    tok, A = tiny[1], fixture_assets()
    f = {"fact_id": "x", "pool": "countries", "answer_A": "France", "answer_B": "Japan", "changed": True,
         "relation": "hq_country", "entity": "Zorvex"}
    it = [{"f": f, "prompt": prompt_ids(tok, "Где Zorvex?", "Кратко.", "eval"), "sub": ["France", "Japan"]}]
    sA = _student_scores(model, tok, A, it, "ru", grad=False)[0][0]
    sB = _student_scores(model, tok, A, it, "ru", grad=False)[0][0]
    d = (sA[0] - sA[1]) - (sB[0] - sB[1])
    assert abs(float(d)) < 1e-6
    d_swapped = (sB[0] - sB[1]) - (sA[0] - sA[1])
    assert abs(float(d) + float(d_swapped)) < 1e-9


def test_metrics_and_incomplete_join():
    from xl import metrics as M
    rows = []
    for e in range(10):
        for k in range(4):
            ch = k < 2
            for w in "AB":
                for t in (0, 1):
                    rows.append({"fact_id": f"e{e}r{k}", "entity": f"e{e}", "changed": ch, "world": w, "template": t,
                                 "correct": (e % 2 == 0) or (w == "A"), "pred": "x" if w == "A" else ("x" if not ch else "y")})
    assert abs(M.rate(rows, True, "paired") - 50.0) < 1e-9
    assert abs(M.rate(rows, None, "acc_A") - 100.0) < 1e-9
    b = M.boot_mean({f"e{i}": float(i % 2) for i in range(10)}, draws=500)
    assert b["lo"] <= b["est"] <= b["hi"]
    with pytest.raises(ValueError):
        M.rate([r for r in rows if not (r["world"] == "B" and r["fact_id"] == "e0r0")], True, "paired")


def test_all_decision_paths(tmp_path):
    from xl.simulate import run_all
    res = run_all(str(tmp_path))
    bad = {k: v for k, v in res.items() if not v["ok"]}
    assert not bad, bad
    assert res["adapter_counterexample"]["flags"], "counterexample must be flagged"
    assert res["damaged_A"]["blocked"] == ["stage3", "stage4"]
    assert res["reader_lora_only"]["framing"].startswith("writer-specific")
    assert res["reader_genuine_pass"]["framing"].startswith("portable")
    assert os.path.exists(tmp_path / "figures" / "fig1_acquisition_retention.png")
    from xl.report import export_publication
    with pytest.raises(SystemExit):
        export_publication(str(tmp_path), str(tmp_path / "pub"))


def test_lock_and_time_cap(tmp_path):
    from xl.control import Ctx, Lock
    with Lock(str(tmp_path / "LOCK")):
        with pytest.raises(RuntimeError):
            with Lock(str(tmp_path / "LOCK")):
                pass
    ctx = Ctx(str(tmp_path / "run"), str(tmp_path), "stage1", C.SHUTDOWN_RESERVE_MIN + 0.0, True, os.path.dirname(os.path.dirname(__file__)))
    assert ctx.should_stop(), "cap inside the shutdown reserve must stop immediately"
    d1 = ctx.job_dir("x", {"a": 1}); d2 = ctx.job_dir("x", {"a": 2})
    assert d1 != d2 and Ctx.done(d1) is None
    Ctx.mark_done(d1, {"ok": 1}); assert Ctx.done(d1) == {"ok": 1}


def _fake_belebele(data_dir, n_links=70):
    rng = random.Random(0)
    for l in C.LANGS:
        with open(os.path.join(data_dir, f"belebele_{l}.jsonl"), "w") as f:
            for i in range(n_links):
                for q in (1, 2):
                    f.write(json.dumps({"link": f"L{i}", "question_number": q, "flores_passage": f"Passage {i} in {l}. " * 5,
                                        "question": f"Q{q}?", "mc_answer1": "a", "mc_answer2": "b", "mc_answer3": "c",
                                        "mc_answer4": "d", "correct_answer_num": rng.randint(1, 4)}) + "\n")


def test_stage1_pipeline_end_to_end_on_cpu(tiny, tmp_path, monkeypatch):
    """Runs the real Stage 1 code path with a tiny random model and tiny splits. The random model cannot learn,
    so the expected outcome is a clean INVALID / INCOMPLETE decision with complete files, not a pass."""
    from xl import data as XD
    from xl.control import Ctx
    from xl.stages import Env, stage_writers
    monkeypatch.setattr(C, "SPLITS", {"FX": 2, "D": 6, "C1": 2, "C2": 2, "C3": 2, "C4": 2, "V": 2, "P1": 2, "P2": 2, "T1": 2, "T2": 2, "T3": 2})
    monkeypatch.setattr(C, "TRAIN", {**C.TRAIN, "epochs": 2, "ckpt_steps": [1], "ckpt_epochs": [1, 2]})
    monkeypatch.setattr(C, "GEN_SUBSET", 3)
    monkeypatch.setattr(C, "MAX_NEW_TOKENS", 4)
    data = tmp_path / "data"
    XD.build_splits(str(data))
    _fake_belebele(str(data))
    ctx = Ctx(str(tmp_path / "run"), str(data), "stage1", 60, True, os.path.dirname(os.path.dirname(__file__)))
    env = Env(ctx, assets=XD.fixture_assets(), tok=tiny[1], model_id=tiny[0])
    out = stage_writers(env, ["lora"])
    assert out["gate_A"]["status"] in ("INVALID", "INCOMPLETE", "FAIL")
    dec = json.load(open(tmp_path / "run" / "decisions.json"))
    assert dec["gates"]["A"]["blocked"] == ["stage3", "stage4"]
    assert os.path.exists(tmp_path / "run" / "predictions.jsonl")
    w = json.load(open(tmp_path / "run" / "writers.json"))
    assert "lora" in w and w["lora"]["attempts"], "attempt log must be recorded"
    # resume: a second call reuses DONE jobs and gives the same decision
    out2 = stage_writers(env, ["lora"])
    assert out2["gate_A"]["status"] == out["gate_A"]["status"]
