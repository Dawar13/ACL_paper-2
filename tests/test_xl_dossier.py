"""CPU tests for the evidence-dossier diagnostics (xl/dossier.py) on the tiny random Qwen2 model (20 blocks)."""
import pytest
import torch
import torch.nn.functional as F

from test_xl import tiny  # noqa: F401  (fixture)


@pytest.fixture()
def setup(tiny, tmp_path):  # noqa: F811
    from xl import data as XD
    from xl.modeling import load_model
    XD.build_splits(str(tmp_path / "d"))
    facts = XD.load_facts(str(tmp_path / "d" / "facts_v2.jsonl"), "P1")[:6]
    return load_model(tiny[0], dtype=torch.float32), tiny[1], XD.fixture_assets(), facts


def _ref_lp(model, prompt, cand, L=None, fact_pos=(), patch=None):
    """Unbatched full-sequence reference. Block: from block L on, positions >= len(prompt)-1 cannot attend fact_pos.
    patch=(layer, vec): residual after `layer` at position len(prompt)-1 replaced by vec."""
    from xl.modeling import layers
    seq = list(prompt) + list(cand[:-1])
    n, p0 = len(seq), len(prompt) - 1
    ids = torch.tensor([seq])
    base = torch.tril(torch.ones(n, n, dtype=torch.bool))
    blocked = base.clone()
    for q in range(p0, n):
        blocked[q, list(fact_pos)] = False
    hs = []
    for l, layer in enumerate(layers(model)):
        if L is not None:
            m = (blocked if l >= L else base)[None, None]
            hs.append(layer.self_attn.register_forward_pre_hook(
                lambda mod, a, kw, m=m: (a, {**kw, "attention_mask": m}), with_kwargs=True))
    if patch is not None:
        pl, vec = patch

        def hook(mod, i, o):
            h = (o[0] if isinstance(o, tuple) else o).clone()
            h[0, p0] = vec
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hs.append(layers(model)[pl].register_forward_hook(hook))
    try:
        with torch.no_grad():
            lg = model(input_ids=ids).logits[0].float()
    finally:
        for h in hs:
            h.remove()
    lp = F.log_softmax(lg, -1)
    return float(sum(lp[p0 + t, cand[t]] for t in range(len(cand))))


def test_tail_score_matches_score_items(setup):
    from xl.dossier import Cond, tail_score
    from xl.evaluate import items_for, score_items
    m, tok, A, Fs = setup
    for cond in ("closed", "context"):
        its = items_for(Fs, A, tok, "A", "ru", "ru", "heldout", cond)
        a = score_items(m, tok, its)
        b = tail_score(m, tok, its, [Cond()], prefix_tokens=200, tail_tokens=40, kv_budget=400)["none"]
        assert [r["pred"] for r in a] == [r["pred"] for r in b]
        assert max(abs(x["lp_gold"] - y["lp_gold"]) for x, y in zip(a, b)) < 1e-3


def test_teacher_items_english_equals_phase1_supplied(setup):
    from xl.dossier import teacher_items
    from xl.evaluate import items_for
    m, tok, A, Fs = setup
    t = teacher_items(Fs, A, tok, "B", "en")
    s = items_for(Fs, A, tok, "B", "en", "en", "heldout", "context")
    assert [x["prompt"] for x in t] == [x["prompt"] for x in s]
    tr = teacher_items(Fs, A, tok, "A", "ru")
    c = items_for(Fs, A, tok, "A", "ru", "ru", "heldout", "closed")
    assert [x["cands"] for x in tr] == [x["cands"] for x in c] and [x["gold"] for x in tr] == [x["gold"] for x in c]
    for it, f in zip(tr, [f for f in Fs for _ in range(len(A.question_sets("ru", f["relation"])[1]))]):
        frag = tok.decode([it["prompt"][k] for k in it["fact_pos"]])
        assert it["entity"] in frag and A.canonical(f["pool"], it["gold"], "en") in frag
        assert it["context"] in frag or frag.strip().startswith(it["entity"])


def test_block_matches_reference_and_no_block_is_identity(setup):
    from xl.dossier import Block, Cond, fact_mask_tensor, tail_score, teacher_items
    m, tok, A, Fs = setup
    its = teacher_items(Fs[:3], A, tok, "A", "ru")
    fm = fact_mask_tensor(its, "cpu")
    out = tail_score(m, tok, its, [Cond(), Block(20, fm), Block(0, fm), Block(7, fm)],
                     prefix_tokens=300, tail_tokens=40, kv_budget=500)
    assert max(abs(x["lp_gold"] - y["lp_gold"]) for x, y in zip(out["none"], out["block20"])) < 1e-4
    assert any(abs(x["lp_gold"] - y["lp_gold"]) > 1e-4 for x, y in zip(out["none"], out["block0"]))
    for k, it in enumerate(its[:4]):
        gi = it["sem"].index(it["gold"])
        for L in (0, 7):
            ref = _ref_lp(m, it["prompt"], it["cands"][gi], L, it["fact_pos"])
            assert abs(ref - out[f"block{L}"][k]["lp_gold"]) < 1e-3


def test_patch_identity_reference_and_capture(setup):
    from xl.dossier import Cond, Patch, capture_final, logit_lens_ranks, tail_score
    from xl.evaluate import items_for
    from xl.phase1b import prompt_states
    m, tok, A, Fs = setup
    its = items_for(Fs[:3], A, tok, "A", "hi", "hi", "heldout", "closed")
    st = capture_final(m, tok, its, ls=list(range(20)))
    ref = prompt_states(m, tok, its, [5])
    assert all(torch.allclose(st[k, 5].float(), ref[k][5], atol=1e-2) for k in range(len(its)))
    own = Patch(5, st[:, 5].float(), "replace", "own5")
    other = Patch(5, st.flip(0)[:, 5].float(), "replace", "other5")
    zero = Patch(5, torch.zeros_like(st[:, 5]).float(), "add", "add0")
    out = tail_score(m, tok, its, [Cond(), own, other, zero], prefix_tokens=300, tail_tokens=40, kv_budget=500)
    assert max(abs(x["lp_gold"] - y["lp_gold"]) for x, y in zip(out["none"], out["own5"])) < 1e-2
    assert max(abs(x["lp_gold"] - y["lp_gold"]) for x, y in zip(out["none"], out["add0"])) < 1e-5
    vec = st.flip(0)[:, 5].float()
    for k, it in enumerate(its[:3]):
        gi = it["sem"].index(it["gold"])
        r = _ref_lp(m, it["prompt"], it["cands"][gi], patch=(5, vec[k]))
        assert abs(r - out["other5"][k]["lp_gold"]) < 1e-2
    # logit lens at the last block = the model's own next-token distribution at the final prompt position
    ids = torch.tensor([its[0]["prompt"]])
    with torch.no_grad():
        top = int(m(input_ids=ids).logits[0, -1].argmax())
    rk = logit_lens_ranks(m, st[:1, 19:20].float(), torch.tensor([[top]]))
    assert int(rk[0, 0, 0]) == 0


def test_switch_extras_keep_target_scoring(setup):
    from xl.dossier import Cond, add_en_cands, tail_score
    from xl.evaluate import items_for, score_items
    m, tok, A, Fs = setup
    its = items_for(Fs[:3], A, tok, "A", "ru", "ru", "heldout", "closed")
    u = add_en_cands(its, A, tok, Fs)
    a = score_items(m, tok, its)
    b = tail_score(m, tok, u, [Cond()], prefix_tokens=300, tail_tokens=60, kv_budget=600)["none"]
    assert [r["pred"] for r in a] == [r["pred"] for r in b] and all("switch_en" in r for r in b)


def test_switch_rate_only_over_items_with_an_english_candidate():
    """Regression (dossier dry run, 29 Dec): years and labels identical in both languages get no English candidate, so
    switch_en is undefined for them; the rate must skip them (it used to raise KeyError)."""
    rows = [{"switch_en": True}, {"switch_en": False}, {}, {}]
    from xl import dossier as XDS
    assert XDS.switch_rate(rows) == (50.0, 2)
    assert XDS.switch_rate([{}, {}]) is None
