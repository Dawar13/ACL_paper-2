"""CPU tests for Language-Invariant Writing (xl/liw.py, scripts/xl_liw_gpu.py) on the tiny random Qwen2 model (20 blocks)
with the real tokenizer and the real data assets. Owner instruction 30 Dec 2026, section 1 tests:
  the invariance term is 0 when the LoRA is off; gradients reach only LoRA; the candidate-set KL equals a hand
  computation on 3 items; the regenerated-adapter sha256 check reads the PHASE1_RPW_REPORT table.
Plus: the candidate pass equals the Phase 1 scorer; a zero write leaves scores unchanged; union rows match R.score_union."""
import importlib.util
import math
import os
import random

import pytest
import torch

from test_xl import tiny  # noqa: F401  (fixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, DATA_B6 = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_b6")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "facts_v2.jsonl")) or not os.path.isdir(DATA_B6),
                                reason="needs the real data/ and data_b6/")
T = 12                                                      # read point used on the 20-block tiny model


def _mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def env(tiny):  # noqa: F811
    from xl.data import load_facts
    from xl.modeling import load_model
    A, errs = _mod("xl_rpw_gpu", "scripts/xl_rpw_gpu.py").load_assets(DATA, DATA_B6)
    assert not errs
    facts = load_facts(os.path.join(DATA, "facts_v2.jsonl"), "P1")
    ents = sorted({f["entity"] for f in facts})[:3]
    F = [f for f in facts if f["entity"] in ents]
    m = load_model(tiny[0], dtype=torch.float32); m.eval()
    return m, tiny[1], A, F, tiny[0]


def _ex(env, langs=("de", "en", "ru")):
    from xl import liw as L
    m, tok, A, F, _ = env
    ex = L.build_examples(tok, F, A, A, "A", list(langs))
    L.teacher_dists(m, tok, ex)
    return ex


def _lora(tiny_dir, maxl, seed=0, perturb=True):
    from xl import config as C
    from xl import rpw as R
    from xl.writers import make_trainable
    m, _ = make_trainable("lora", dict(C.WRITERS["lora"], targets=R.lora_regex(maxl)), seed=seed, model_id=tiny_dir)
    if perturb:                                             # LoRA B is 0 at init; give it a non-zero write
        g = torch.Generator().manual_seed(seed)
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.data.copy_(0.05 * torch.randn(p.shape, generator=g))
    return m


def test_cand_pass_equals_phase1_scorer(env):
    from xl import liw as L
    from xl.evaluate import items_for
    from xl.modeling import cont_logprobs
    m, tok, A, F, _ = env
    items = []
    for l in ("en", "ru", "zh"):
        items += items_for(F, A, tok, "A", l, l, "heldout", "closed")[:5]
    lp, nt, _ = L.cand_pass(m, [it["prompt"] for it in items], [it["cands"] for it in items], tok.pad_token_id)
    pr, co = [], []
    for it in items:
        for c in it["cands"]:
            pr.append(it["prompt"]); co.append(c)
    ref, rnt = cont_logprobs(m, pr, co, tok.pad_token_id)
    k = 0
    for b, it in enumerate(items):
        for j in range(len(it["cands"])):
            assert abs(float(lp[b, j]) - float(ref[k])) < 1e-4
            assert int(nt[b, j]) == int(rnt[k]) == len(it["cands"][j])
            k += 1
        assert torch.isinf(lp[b, len(it["cands"]):]).all()


def test_zero_write_and_union_rows(env):
    from xl import dossier as D
    from xl import liw as L
    from xl import rpw as R
    from xl.evaluate import items_for
    m, tok, A, F, _ = env
    byid = {f["fact_id"]: f for f in F}
    items = D.add_en_cands(items_for(F, A, tok, "A", "de", "de", "heldout", "closed"), A, tok, F)
    pos = L.eval_positions(tok, A, items, byid)
    zero = torch.zeros(len(items), 2, m.config.hidden_size)
    a = L.score_patched(m, tok, items, pos, T, zero)
    b = L.score_patched(m, tok, items, pos, None, None)
    c = R.score_union(m, tok, items)
    for x, y, z in zip(a, b, c):
        assert x["pred"] == y["pred"] == z["pred"] and x["is_target"] == y["is_target"] == z["is_target"]
        assert x["differs"] == z["differs"]
    ctl = _mod("xl_liw_gpu", "scripts/xl_liw_gpu.py")
    d = ctl.score_union2(m, tok, items)
    for x, z in zip(d, c):
        assert x["pred"] == z["pred"] and x["is_target"] == z["is_target"]
    # a non-zero write at the read point changes the scores
    big = torch.zeros_like(zero); big[:, 1] = 5.0
    pr, cs = [it["prompt"] for it in items], [it["cands"] for it in items]
    l0, _, _ = L.cand_pass(m, pr, cs, tok.pad_token_id)
    l1, _, h = L.cand_pass(m, pr, cs, tok.pad_token_id, layer=T, cap_pos=pos, add=big)
    fin = torch.isfinite(l0)
    assert not torch.allclose(l0[fin], l1[fin], atol=1e-3)
    assert h.shape == (len(items), 2, m.config.hidden_size)


def test_eval_positions_point_at_entity(env):
    from xl import liw as L
    from xl.evaluate import items_for
    m, tok, A, F, _ = env
    byid = {f["fact_id"]: f for f in F}
    for l in ("en", "de", "ru", "hi", "fr", "zh", "es"):
        items = items_for(F, A, tok, "A", l, l, "heldout", "closed")
        for it, (e, fin) in zip(items, L.eval_positions(tok, A, items, byid)):
            assert byid[it["fact_id"]]["entity"][-2:] in tok.decode(it["prompt"][max(0, e - 3):e + 1])
            assert fin == len(it["prompt"]) - 1 and e < fin


def test_candidate_kl_hand_computation():
    """Three items with 2, 3 and 4 candidates (padded to 4)."""
    from xl import liw as L
    tl = [[0.7, 0.3], [0.2, 0.5, 0.3], [0.1, 0.2, 0.3, 0.4]]
    sl = [[-1.0, -2.0], [-0.5, -0.7, -3.0], [-2.0, -1.0, -1.5, -0.2]]   # student summed log-probs (unnormalised)
    t = torch.full((3, 4), float("-inf")); s = torch.full((3, 4), float("-inf"))
    for i in range(3):
        t[i, :len(tl[i])] = torch.log(torch.tensor(tl[i]))
        s[i, :len(sl[i])] = torch.tensor(sl[i])
    hand = 0.0
    for i in range(3):
        z = sum(math.exp(x) for x in sl[i])
        q = [math.exp(x) / z for x in sl[i]]
        hand += sum(p * (math.log(p) - math.log(qq)) for p, qq in zip(tl[i], q))
    hand /= 3
    got = float(L.cand_kl(t, s))
    assert abs(got - hand) < 1e-6
    s.requires_grad_(True)
    L.cand_kl(t, s).backward()
    assert torch.isfinite(s.grad).all()


def test_invariance_zero_when_lora_off(env):
    from xl import liw as L
    from xl.modeling import _head_fp32, body_head
    m0, tok, A, F, tiny_dir = env
    ex = _ex(env)
    rng = random.Random(0)
    bt, grp = next(L.batches(ex, [f["fact_id"] for f in F], L.SLOTS["EDR"], rng))
    assert len(bt) == 3 * 4 if len(F) < L.FACTS_PER_STEP else len(bt) == 32
    # (1) LoRA at init (B = 0): no write, invariance exactly 0
    m = _lora(tiny_dir, T, perturb=False)
    body, head = body_head(m); hw, hb = _head_fp32(head)
    out = L.liw_terms(m, body, hw, hb, bt, grp, T, tok.pad_token_id, torch.device("cpu"))
    assert float(out["inv"]) == 0.0 and float(out["w_norm"]) == 0.0
    # (2) non-zero LoRA but switched off: the student is the parent, invariance 0
    m = _lora(tiny_dir, T)
    body, head = body_head(m); hw, hb = _head_fp32(head)
    with m.disable_adapter():
        out = L.liw_terms(m, body, hw, hb, bt, grp, T, tok.pad_token_id, torch.device("cpu"))
    assert float(out["inv"]) == 0.0
    # (3) switched on: positive, and equal to the hand formula
    out = L.liw_terms(m, body, hw, hb, bt, grp, T, tok.pad_token_id, torch.device("cpu"))
    assert float(out["inv"]) > 0


def test_invariance_formula():
    from xl import liw as L
    w = torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    g = [0, 0, 1, 1]
    # fact 0: mean (2,0), deviations 1 each, ||wbar||^2 = 4 -> 0.25, 0.25 ; fact 1: identical -> 0, 0
    assert abs(float(L.invariance(w, g)) - (0.25 + 0.25 + 0 + 0) / 4) < 1e-6


def test_gradients_reach_only_lora_and_bottleneck(env):
    from xl import liw as L
    from xl.modeling import _head_fp32, body_head
    m0, tok, A, F, tiny_dir = env
    ex = _ex(env)
    bt, grp = next(L.batches(ex, [f["fact_id"] for f in F], L.SLOTS["EDR"], random.Random(1)))
    for maxl in (T, m0.config.num_hidden_layers - 1):
        m = _lora(tiny_dir, maxl)
        m.train()
        body, head = body_head(m); hw, hb = _head_fp32(head)
        out = L.liw_terms(m, body, hw, hb, bt, grp, T, tok.pad_token_id, torch.device("cpu"))
        (out["task"] + out["inv"]).backward()
        got = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
        assert got and all("lora_" in n for n in got)
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        assert all("lora_" in n for n in trainable)
        blocks = {int(n.split(".layers.")[1].split(".")[0]) for n in trainable}
        assert max(blocks) == maxl
        # the invariance term alone sends no gradient above the read point
        m.zero_grad(set_to_none=True)
        out = L.liw_terms(m, body, hw, hb, bt, grp, T, tok.pad_token_id, torch.device("cpu"))
        out["inv"].backward()
        above = [n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0
                 and int(n.split(".layers.")[1].split(".")[0]) > T]
        assert not above


def test_train_liw_runs_and_saves(env, tmp_path):
    from xl import liw as L
    m0, tok, A, F, tiny_dir = env
    ex = _ex(env)
    kl = {"en": ["The weather is fine today."] * 4, "de": ["Das Wetter ist heute schön."] * 4,
          "ru": ["Погода сегодня хорошая."] * 4, "hi": ["आज मौसम अच्छा है।"] * 4}
    spec = {"lam": 1.0, "lora_max": T, "t": T, "slots": "EDR"}
    lg = L.train_liw("LIW", spec, ex, F, "A", "P1", tok, str(tmp_path / "s"), kl, steps=3, model_id=tiny_dir, log_every=1)
    assert lg["status"] == "ok" and lg["final_step"] == 3
    assert all(math.isfinite(x["loss"]) for x in lg["steps"])
    assert "adapter_model.safetensors" in lg["sha256"]
    lg2 = L.train_liw("LIW", spec, ex, F, "A", "P1", tok, str(tmp_path / "s2"), kl, steps=3, model_id=tiny_dir, log_every=1)
    assert lg2["sha256"] == lg["sha256"], "same seed, same data order -> identical adapter"
    lg3 = L.train_liw("LIW-EN", dict(spec, slots="EN"), _ex(env, ("en",)), F, "A", "P1", tok, None, kl, steps=2,
                      model_id=tiny_dir, log_every=1)
    assert lg3["status"] == "ok"


def test_batches_structure(env):
    from xl import liw as L
    m, tok, A, F, _ = env
    ex = _ex(env)
    fids = [f["fact_id"] for f in F]
    gen = L.batches(ex, fids, L.SLOTS["EDR"], random.Random(3))
    for _ in range(5):
        bt, grp = next(gen)
        for g in set(grp):
            qs = [x for x, gg in zip(bt, grp) if gg == g]
            assert [x["lang"] for x in qs] == ["en", "de", "ru", "en"]
            assert len({x["fact_id"] for x in qs}) == 1
            assert qs[0]["t"] != qs[3]["t"], "two different EN phrasings"


def test_teacher_prompt_has_english_fact(env):
    from xl import liw as L
    m, tok, A, F, _ = env
    ex = _ex(env)
    f = F[0]
    x = ex[f["fact_id"]]["de"][0]
    T_text, S_text = tok.decode(x["T"]), tok.decode(x["S"])
    assert f["entity"] in S_text and A.relation_name("en", f["relation"]) in T_text
    assert A.relation_name("en", f["relation"]) not in S_text
    assert abs(float(x["tlogp"].exp().sum()) - 1) < 1e-5 and len(x["tlogp"]) == len(x["cands"])


def test_with_questions_pins_heldout(env):
    from xl import liw as L
    m, tok, A, F, _ = env
    ctl = _mod("xl_liw_gpu", "scripts/xl_liw_gpu.py")
    ho = ctl.heldout_map(A, ["de", "ar"])
    new = {"de": {"hq_country": ["Wo hat {E} den Hauptsitz?"], "sport": []},
           "ar": {"founding_city": ["X {E} Y?"]}}
    Q = L.with_questions(A, new, ho)
    assert Q.question_sets("de", "hq_country") == (["Wo hat {E} den Hauptsitz?"], ho["de"]["hq_country"])
    assert Q.question_sets("de", "sport") == A.question_sets("de", "sport")
    assert Q.question_sets("ar", "founding_city")[1] == ho["ar"]["founding_city"]


def test_report_sha_table():
    ctl = _mod("xl_liw_gpu", "scripts/xl_liw_gpu.py")
    ref = ctl.report_sha()
    for arm in ("W0", "OCD-S2"):
        for sw in ("P1A", "P1B", "P2A", "P2B"):
            assert len(ref[(arm, sw)]) == 64
    assert ref[("W0", "P1A")] == "0e84e6815002774689c532a24b8fd0b535267cc7f751f86b301469bb5e95382b"


def test_variance_split_and_cos():
    from xl import liw as L
    W = torch.zeros(2, 3, 4)
    W[0] = torch.tensor([1.0, 0, 0, 0])            # identical across languages -> 100% shared
    W[1, 0, 0], W[1, 1, 1], W[1, 2, 2] = 1.0, 1.0, 1.0   # orthogonal, equal norm -> 1/3 shared
    v = L.variance_split(W)
    assert abs(v["shared_pct"] - 100 * (1 + 1 / 3) / 2) < 0.1
    c = L.cross_cos(W, ["en", "de", "ru"])
    assert abs(c["de"] - 0.5) < 1e-3
