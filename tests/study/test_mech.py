"""CPU tests for xl/study/mech.py (Part M, G6, Lu vectors, Wang shortcut) on the tiny random Qwen2 models.

Required by the brief: the pool-restricted logit lens equals a brute-force computation; patching with an identical
source and target leaves the outputs unchanged; entity token-id mismatches are detected; M6 statistics on a synthetic
ΔW; M8 with k = 0 equals the full adapter and k = nb equals the parent. Plus smoke/consistency tests of the rest."""
import copy
import math
import os

import numpy as np
import pytest
import torch

SCR = "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad"
TINYQ, TINY28 = os.path.join(SCR, "tinyq"), os.path.join(SCR, "tiny28")
pytestmark = pytest.mark.skipif(not os.path.isdir(TINYQ), reason="tiny models not available")

EN = ["red", "blue", "green", "black", "white"]
RU = ["красный", "синий", "зелёный", "чёрный", "белый"]


def _load(path):
    from xl.modeling import load_model, load_tokenizer
    tok = load_tokenizer(path)
    m = load_model(path, dtype=torch.float32)
    S = {"tok": tok, "pad": tok.pad_token_id, "wrapper": "eval", "log": lambda s: None}
    return m, tok, S


@pytest.fixture(scope="module")
def tiny():
    return _load(TINYQ)


@pytest.fixture(scope="module", params=["tinyq", "tiny28"])
def both(request, tiny):
    if request.param == "tinyq":
        return tiny
    if not os.path.isdir(TINY28):
        pytest.skip("tiny28 missing")
    return _load(TINY28)


def make_items(tok, lang, n=8, world="A", quote=False, start=0):
    from xl.modeling import answer_ids, prompt_ids
    out = []
    for k in range(start, start + n):
        ent = f"Varomex{k}"
        if lang == "en":
            q = f"What colour is the logo of {ent}?"
        else:
            q = f"Какого цвета логотип «{ent}»?" if quote else f"Какого цвета логотип {ent}?"
        out.append({"fact_id": f"f{k}", "entity": ent, "relation": "logo_color" if k % 2 else "mascot", "changed": True,
                    "q_lang": lang, "a_lang": lang, "world": world, "template": 0, "fmt": "F3",
                    "prompt": prompt_ids(tok, q, "Answer briefly."),
                    "cands": [answer_ids(tok, w) for w in (EN if lang == "en" else RU)],
                    "cands_en": [answer_ids(tok, w) for w in EN], "sem": list(EN), "gold": EN[k % 5],
                    "user": "Answer briefly.\n" + q})
    return out


def union_item(it):
    """The same item in the battery's union format (sem_l/idx_l, sem_en/idx_en, deduplicated cands)."""
    cands, index = [], {}

    def add(c):
        t = tuple(c)
        if t not in index:
            index[t] = len(cands); cands.append(list(c))
        return index[t]
    idx_l = [add(c) for c in it["cands"]]
    idx_en = [add(c) for c in it["cands_en"]]
    u = {k: v for k, v in it.items() if k not in ("cands", "cands_en", "sem")}
    u.update(cands=cands, sem_l=list(it["sem"]), idx_l=idx_l, sem_en=list(it["sem"]), idx_en=idx_en)
    return u


# ------------------------------------------------------------------------------------------------ M1
def _brute_lens(m, it, view):
    """Single unpadded forward, hooks on every block, final norm + lm_head per block: ranks and probabilities."""
    from xl.modeling import body_head, layers
    body, head = body_head(m)
    got = {}
    hs = [lay.register_forward_hook(lambda mod, i, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1]))
          for l, lay in enumerate(layers(m))]
    with torch.no_grad():
        logits = m(input_ids=torch.tensor([it["prompt"]])).logits[0, -1]
    for h in hs:
        h.remove()
    res = []
    for l in range(len(layers(m))):
        with torch.no_grad():
            lp = torch.log_softmax(head(body.norm(got[l])).double(), -1)
        r = {}
        for form, idx, g in (("l", view.idx_l, view.g_l), ("en", view.idx_en, view.g_en)):
            sc = [float(lp[view.cands[j][0]]) for j in idx]
            r["rank_" + form] = sum(s > sc[g] for s in sc)
            r["p_" + form] = math.exp(sc[g])
        res.append(r)
    return res, torch.log_softmax(logits.double(), -1), lp


def test_m1_pool_lens_equals_brute_force(both):
    from xl.study import mech as M
    m, tok, S = both
    items = make_items(tok, "ru", 5) + make_items(tok, "en", 3)
    items.append(union_item(items[0]))
    out = M.m1_conversion(S, m, items, chunk=3)
    nb = M.n_blocks(m)
    for it, row in zip(items, out["rows"]):
        v = M.view(S, it)
        bf, final_lp, last_lens = _brute_lens(m, it, v)
        assert torch.allclose(final_lp, last_lens, atol=1e-5)          # the lens at the last block = the output
        for l in range(nb):
            assert row["rank_l"][l] == bf[l]["rank_l"]
            assert row["rank_en"][l] == bf[l]["rank_en"]
            assert row["p_l"][l] == pytest.approx(bf[l]["p_l"], rel=1e-4, abs=1e-9)
            assert row["p_en"][l] == pytest.approx(bf[l]["p_en"], rel=1e-4, abs=1e-9)
        L50 = M.depth_layer(nb, 0.5)
        top = [bf[l]["rank_l"] == 0 or bf[l]["rank_en"] == 0 for l in range(nb)]
        fl = [l for l in range(L50, nb) if top[l]]
        assert row["found_layer"] == (fl[0] if fl else None)
        assert row["found_m2"] == any(top[L50:nb - 2])
        if row["converted"] is not None:
            assert row["converted"] == (bf[-1]["p_l"] > bf[-1]["p_en"])
    assert set(out["summary"]) == {"ru", "en"}


def test_union_and_phase1_items_score_identically(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    items = make_items(tok, "ru", 4)
    a = M.score_items(S, m, items)
    b = M.score_items(S, m, [union_item(it) for it in items])
    for k in ("ct", "ce", "pt", "pe"):
        assert (a[k] == b[k]).all()
    assert np.allclose(a["lpt"], b["lpt"], atol=1e-5) and np.allclose(a["lpe"], b["lpe"], atol=1e-5)


# ------------------------------------------------------------------------------------------------ M2
def test_identical_source_patches_change_nothing(both):
    from xl.study import mech as M
    m, tok, S = both
    items = make_items(tok, "ru", 6)
    base = M.score_items(S, m, items)
    nb = M.n_blocks(m)
    plan, bad = M.read_plan(S, items, items)
    assert not bad and all(p["ok"] for p in plan)
    ed = M.read_edits(S, m, [it["prompt"] for it in items], [p["src_pos"] for p in plan], [p["pos"] for p in plan],
                      M.depth_layer(nb, 0.5))
    r = M.score_items(S, m, items, edits=ed)
    for k in range(len(items)):
        assert torch.allclose(r["lp"][k], base["lp"][k], atol=1e-5)
    for layer in range(nb):
        r = M.score_items(S, m, items, edits=M.find_edits(S, m, [it["prompt"] for it in items], layer))
        for k in range(len(items)):
            assert torch.allclose(r["lp"][k], base["lp"][k], atol=1e-5)
    z = torch.zeros(m.config.hidden_size)
    r = M.score_items(S, m, items, edits=M.vec_edits(items, nb - 2, {"*": z}))
    assert all(torch.allclose(r["lp"][k], base["lp"][k], atol=1e-6) for k in range(len(items)))
    # end to end: an identical source rescues nothing and flips nothing
    res = M.m2_decompose(S, m, items, items, {"find_layer": M.depth_layer(nb, 0.5), "say_layer": nb - 2,
                                              "say_vecs": {"*": z}})
    for row in res["rows"]:
        assert not row["read"] and not row["find"] and not row["say"]
        assert not row["flip_read"] and not row["flip_find"] and not row["flip_say"]
        if not row["correct"]:
            assert row["cls"] in ("say", "unresolved")
    assert res["summary"]["all"]["sanity_flips_le_5pct"]


def test_entity_token_mismatch_detected(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    en = make_items(tok, "en", 4)
    ru_ok = make_items(tok, "ru", 2)
    ru_bad = make_items(tok, "ru", 2, quote=True, start=2)              # «Varomex2»: no leading space -> other ids
    items = ru_ok + ru_bad
    src = M.pair_source(items, en)
    assert [s["fact_id"] for s in src] == ["f0", "f1", "f2", "f3"]
    plan, bad = M.read_plan(S, items, src)
    assert [p["ok"] for p in plan] == [True, True, False, False]
    assert len(bad) == 2 and all(b["why"] == "entity token ids differ" for b in bad)
    for b in bad:
        assert b["ids"] != b["src_ids"]
    for p, it, s in zip(plan[:2], items[:2], src[:2]):
        assert [it["prompt"][j] for j in p["pos"]] == [s["prompt"][j] for j in p["src_pos"]]
    res = M.m2_decompose(S, m, items, en, {"find_layer": 4, "say_layer": 6,
                                           "say_vecs": {"*": torch.zeros(m.config.hidden_size)}})
    assert [r["read_testable"] for r in res["rows"]] == [True, True, False, False]
    assert len(res["read_skipped"]) == 2
    for r in res["rows"][2:]:
        if not r["correct"]:
            assert r["cls"] in ("say", "read_untestable")


def test_choose_find_layer_in_band(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    r = M.choose_find_layer(S, m, make_items(tok, "ru", 6), make_items(tok, "en", 6))
    nb = M.n_blocks(m)
    assert r["layer"] in M.layer_span(nb, 0.4, 0.6)


# ------------------------------------------------------------------------------------------------ Lu
def test_lu_vectors_and_selection_smoke(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    train = make_items(tok, "ru", 8) + make_items(tok, "en", 8)
    dev = make_items(tok, "ru", 4, start=8)
    it = train[0]
    assert M.user_text(S, {**it, "user": None}) == it["user"]          # cut out of the chat prompt
    ip = M.icl_prompt(S, train[1:3], it)
    assert tok.decode(ip).count("Answer briefly.") == 3
    tv = M.lu_translation_vectors(S, m, train, per_lang=True)
    nb = M.n_blocks(m)
    assert tv["layers"] == [L for L in M.layer_span(nb, 0.7, 1.0) if 1 <= L <= nb - 1]
    assert tv["vec"]["*"].shape == (len(tv["layers"]), m.config.hidden_size) and "ru" in tv["vec"]
    assert tv["n_T"] == 5                                                 # 5 distinct (EN label, ru) pairs
    rv = M.lu_recall_vectors(S, m, train)
    assert rv["n"] == len(train) and rv["vec"].shape[0] == len(rv["layers"])
    sel = M.lu_select(S, m, train, dev, recall_scales=(1, 2), translation_scales=(1.0,))
    assert sel["recall"]["layer"] in rv["layers"] and sel["translation"]["layer"] in tv["layers"]
    out = M.m3_lu_interventions(S, m, {"taught": dev, "native": make_items(tok, "ru", 4, start=12)}, sel)
    assert set(out["sets"]["taught"]["ru"]) >= {"base", "recall", "translation", "both", "gain_both"}
    assert "taught" in out["h2_m3"]
    split = M.lu_split(S, m, dev, layer=nb - 2)
    assert split["layer"] == nb - 2 and split["by_lang"]["ru"]["n"] == 4
    assert M.lu_match("Ber", "Berlin") and M.lu_match(" berlin", "Berlin") and not M.lu_match(" ", "Berlin")


# ------------------------------------------------------------------------------------------------ M4, M5
def test_m4_geometry_smoke(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    en = make_items(tok, "en", 10)
    ru = make_items(tok, "ru", 10)
    nb, d = M.n_blocks(m), m.config.hidden_size
    g = torch.Generator().manual_seed(0)
    cen = {"layers": list(range(nb)), "relations": {
        r: {"values": EN, "C": torch.randn(nb, len(EN), d, generator=g)} for r in ("logo_color", "mascot")}}
    out = M.m4_geometry(S, m, en, ru, centroids=cen, bridge_layer=4, probe_layers=[2, 4],
                        item_y={(f"f{k}", "ru"): 0.1 * k for k in range(10)}, arm="T1")
    assert len(out["mvl"]["ru"]) == nb and out["mvl"]["ru"][0]["n"] == 10
    assert set(out["concept"]) == {"en", "ru"} and out["concept_bridge"]["ru"]["n"] == 10
    assert set(out["probe"]) == {"2", "4"} and "selectivity" in out["probe"]["4"]["ru"]
    assert out["pca"]["layers"] == [M.depth_layer(nb, 0.25), 4, M.depth_layer(nb, 0.9)]
    assert len(out["scatter"]) == 10 and out["scatter"][3]["y"] == pytest.approx(0.3)


def test_m5_trace_and_knockout(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    it = make_items(tok, "en", 1)[0]
    tr0 = M.causal_trace(S, m, it, noise=0.0, samples=2)
    assert tr0["low"] == pytest.approx(tr0["high"], rel=1e-5)
    assert torch.allclose(tr0["scores"], torch.full_like(tr0["scores"], tr0["high"]), rtol=1e-4)
    tr = M.causal_trace(S, m, it, noise=0.5, samples=3)
    nb = M.n_blocks(m)
    assert tr["scores"].shape == (nb, tr["T"] - tr["s0"])
    # restoring the last position at the last block restores the clean output exactly
    assert tr["scores"][nb - 1, -1] == pytest.approx(tr["high"], rel=1e-4)
    cats = M.meng_categories(tr["scores"] - tr["low"], tr["s0"], tr["s1"], tr["T"])
    assert cats.shape == (nb, 6) and np.isfinite(cats[:, 0]).all()
    ko = M.attention_knockout(S, m, make_items(tok, "ru", 3), window=3)
    assert ko["rel_change"].shape == (3, nb) and torch.isfinite(ko["rel_change"]).all()
    res = M.m5_tracing(S, m, make_items(tok, "en", 3) + make_items(tok, "ru", 3), n_facts=2, samples=2, window=3)
    assert res["n_facts"] == 2 and set(res["by_lang"]) == {"en", "ru"}


# ------------------------------------------------------------------------------------------------ M6, M7
def test_m6_stats_on_synthetic_delta(tiny):
    from scipy.stats import kurtosis
    from xl.study import mech as M
    m, tok, S = tiny
    nb, d, dff = M.n_blocks(m), m.config.hidden_size, m.config.intermediate_size
    g = torch.Generator().manual_seed(1)
    U, _ = torch.linalg.qr(torch.randn(d, 2, generator=g))
    V, _ = torch.linalg.qr(torch.randn(dff, 2, generator=g))
    down = 3.0 * U[:, :1] @ V[:, :1].T + 1.0 * U[:, 1:] @ V[:, 1:].T          # (d, dff), singular values 3 and 1
    gate = torch.zeros(dff, d)
    gate[5] = 2.0
    o = torch.outer(U[:, 0], torch.randn(d, generator=g))                        # rank-1 o_proj change
    delta = {(3, "down_proj"): down, (3, "gate_proj"): gate, "model.layers.4.self_attn.o_proj.weight": o}
    lab = M.label_token_sets(S, make_items(tok, "ru", 3) + make_items(tok, "en", 3))
    # the EN label set = the top-50 tokens promoted by the o_proj direction -> its EN share must be 1
    from xl.modeling import body_head
    body, head = body_head(m)
    u = torch.linalg.svd(o, full_matrices=False)[0][:, 0]
    lg = (head.weight * body.norm.weight) @ u
    lg = -lg if (-lg).max() > lg.max() else lg
    lab = {"en": set(torch.topk(lg, 50).indices.tolist()), "l": lab["l"]}
    lda = {3: U[:, :1].T.numpy(), 4: U[:, :1].T.numpy()}
    out = M.m6_weights(S, m, delta, label_sets=lab, lda=lda, draws=50)
    per = {(r["layer"], r["module"]): r for r in out["per"]}
    r = per[(3, "down_proj")]
    W = m.model.layers[3].mlp.down_proj.weight
    assert r["fro"] == pytest.approx(math.sqrt(10), rel=1e-5)
    assert r["rel"] == pytest.approx(math.sqrt(10) / float(W.norm()), rel=1e-5)
    assert r["mean_abs"] == pytest.approx(float(down.abs().mean()), rel=1e-4)
    assert r["max_abs"] == pytest.approx(float(down.abs().max()), rel=1e-4)
    assert r["kurtosis"] == pytest.approx(float(kurtosis(down.flatten().numpy(), fisher=True, bias=True)), rel=1e-4)
    p = np.array([0.75, 0.25])
    assert r["erank"] == pytest.approx(math.exp(-(p * np.log(p)).sum()), rel=1e-4)
    assert r["sv_top"][:2] == pytest.approx([3.0, 1.0], rel=1e-5)
    assert r["lang_energy"]["obs"] == pytest.approx(0.9, rel=1e-4)              # U[:,0] carries 9 of 10 energy
    assert r["lang_energy"]["random_mean"] < 0.2 and r["lang_energy"]["ratio"] > 4
    assert per[(4, "o_proj")]["lens"]["en"] == pytest.approx(1.0) and per[(4, "o_proj")]["lens"]["n_dirs"] == 1
    assert per[(3, "down_proj")]["lens"]["n_dirs"] == 2
    assert set(out["hist"]) == {"4.o_proj"} and sum(out["hist"]["4.o_proj"]["counts"]) == d * d   # 25/50/90% = 2, 4, 7
    cmap = M.neuron_change_map(delta, nb, dff)
    exp = down.pow(2).sum(0).sqrt()
    exp[5] += 2.0 * math.sqrt(d)
    assert torch.allclose(cmap[3], exp, atol=1e-5) and float(cmap[[0, 1, 2, 4, 5, 6, 7]].sum()) == 0
    top = M.top_mask(cmap, 0.01)
    assert int(top.sum()) == math.ceil(0.01 * nb * dff) and bool(top[3, 5])
    jm = M.jaccard_matrix({"a": cmap, "b": cmap, "c": torch.rand(nb, dff, generator=g)}, draws=20)
    assert jm["a|b"]["jaccard"] == 1.0 and jm["a|b"]["ratio"] > 1
    bn = M.band_norms(delta, nb)
    assert sum(v ** 2 for v in bn.values()) == pytest.approx(10 + 4 * d + float(o.pow(2).sum()), rel=1e-5)
    pa = M.principal_angles(M.top_dirs(delta), M.top_dirs({(3, "down_proj"): 5 * down}))
    assert pa["per"][0]["mean_cos2"] == pytest.approx(1.0, abs=1e-5)


def test_m7_overlap_h8_and_ablation(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    nb, dff = M.n_blocks(m), m.config.intermediate_size
    cmap = torch.rand(nb, dff, generator=torch.Generator().manual_seed(2))
    lape = M.load_lape({"en": [[0, 1], [0, 2], [3, 7]], "ru": {"2": [4, 5]}, "zh": [[1, 2]] + [[] for _ in range(nb - 1)]},
                       nb=nb)
    assert lape["en"] == {0: [1, 2], 3: [7]} and lape["ru"] == {2: [4, 5]} and lape["zh"] == {0: [1, 2]}
    allm = torch.ones(nb, dff, dtype=torch.bool)
    h = M.h8_statistic(cmap, allm, draws=50)
    assert h["share"] == pytest.approx(1.0) and h["ratio"] == pytest.approx(1.0)
    cmap2 = cmap.clone()
    cmap2[0, 1] = cmap2[0, 2] = cmap2[3, 7] = 100.0
    ov = M.m7_overlap({"T1": cmap2}, lape)
    assert ov["T1"]["en"]["ratio"] > 10 and ov["T1"]["en"]["n_neurons"] == 3
    assert M.h8_statistic(cmap2, M.lape_mask(lape["en"], nb, dff), draws=50)["ratio"] > 10
    items = make_items(tok, "ru", 4)
    res = M.m7_ablation(S, m, items, M.lape_mask(lape["en"], nb, dff), seeds=(0,))
    assert res["n_neurons"] == 3 and res["base"]["n"] == 4
    res2 = M.m7_ablation(S, m, items, M.lape_mask(lape["en"], nb, dff), measure="lang", seeds=(0,))
    assert res2["measure"] == "lang"


# ------------------------------------------------------------------------------------------------ M8
def test_m8_delta_setter_endpoints(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    nb = M.n_blocks(m)
    items = make_items(tok, "ru", 4) + make_items(tok, "en", 4)
    g = torch.Generator().manual_seed(3)
    delta = {(l, mod): 0.05 * torch.randn(M._module(m, l, mod).weight.shape, generator=g)
             for l in range(nb) for mod in ("down_proj", "o_proj")}
    parent = M.score_items(S, m, items)
    full_m = copy.deepcopy(m)
    with torch.no_grad():
        for (l, mod), dw in delta.items():
            M._module(full_m, l, mod).weight += dw
    full = M.score_items(S, full_m, items)
    st = M.DeltaSetter(m, delta)
    st(set(range(0, nb)))                                   # upper k = 0: everything kept
    r = M.score_items(S, m, items)
    assert all(torch.allclose(r["lp"][k], full["lp"][k], atol=1e-5) for k in range(len(items)))
    st(set(range(nb, nb)))                                  # upper k = nb: nothing kept
    r = M.score_items(S, m, items)
    assert all(torch.equal(r["lp"][k], parent["lp"][k]) for k in range(len(items)))
    res = M.m8_depth(S, m, st, items[4:], items[:4])
    assert res["ks"][0] == 0 and res["ks"][-1] == nb and len(res["ks"]) == 8
    up = {c["k"]: c for c in res["curves"]["upper"]}
    assert up[0]["en"]["est"] == pytest.approx(float(full["ct"][4:].mean()))
    assert up[nb]["en"]["est"] == pytest.approx(float(parent["ct"][4:].mean()))
    lo = {c["k"]: c for c in res["curves"]["lower"]}
    assert lo[nb]["non_en"]["est"] == pytest.approx(float(full["ct"][:4].mean()))
    r = M.score_items(S, m, items)                           # restore() puts the parent back
    assert all(torch.equal(r["lp"][k], parent["lp"][k]) for k in range(len(items)))
    assert "est" in res["h4"]


def test_m8_lora_setter_endpoints(tiny):
    peft = pytest.importorskip("peft")
    from xl.study import mech as M
    m, tok, S = tiny
    nb = M.n_blocks(m)
    items = make_items(tok, "ru", 3)
    base = copy.deepcopy(m)
    parent = M.score_items(S, base, items)
    torch.manual_seed(4)
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False)
    pm = peft.get_peft_model(copy.deepcopy(base), cfg).eval()
    full = M.score_items(S, pm, items)
    assert not all(torch.allclose(full["lp"][k], parent["lp"][k], atol=1e-4) for k in range(len(items)))
    st = M.LoraSetter(pm)
    assert st.all == set(range(nb))
    st(set(range(0, nb)))
    r = M.score_items(S, pm, items)
    assert all(torch.allclose(r["lp"][k], full["lp"][k], atol=1e-6) for k in range(len(items)))
    st(set())
    r = M.score_items(S, pm, items)
    assert all(torch.allclose(r["lp"][k], parent["lp"][k], atol=1e-5) for k in range(len(items)))
    st.restore()
    r = M.score_items(S, pm, items)
    assert all(torch.allclose(r["lp"][k], full["lp"][k], atol=1e-6) for k in range(len(items)))


def test_h4_statistic_definition():
    from xl.study import mech as M
    rows = []
    acc = {0: 1.0, 2: 0.95, 4: 0.92, 6: 0.5, 8: 0.95}      # retention drops below 90% at k = 6
    for k, a in acc.items():
        for e in range(40):
            rows.append({"fact_id": f"f{e}", "entity": f"e{e}", "q_lang": "en", "side": "upper", "k": k,
                         "correct": float(e < a * 40)})
    r = M.h4_statistic(rows, 8, sorted(acc))
    assert r["est"] == pytest.approx(4 / 8)


# ------------------------------------------------------------------------------------------------ M9, M10
def test_m9_steering_smoke(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    S2 = dict(S, flores={"dev": {"eng_Latn": ["The cat sat on the mat.", "It rained all day."],
                                 "rus_Cyrl": ["Кошка сидела на коврике.", "Весь день шёл дождь."]}})
    dirs = M.language_directions(S2, m, ["ru"])
    nb = M.n_blocks(m)
    assert dirs["layers"] == [l for l in range(nb) if l >= math.ceil(2 * nb / 3)] and "ru" in dirs["dirs"]
    test = make_items(tok, "ru", 4)
    say_rows = [dict(M._meta(it), cls="say") for it in test[:2]]
    out = M.m9_steering(S2, m, dirs, {"ru": make_items(tok, "ru", 3, start=5)}, {"ru": test}, say_rows,
                        native_items={"ru": make_items(tok, "ru", 2, start=9)}, en_items=make_items(tok, "en", 2),
                        alphas=(1, 2))
    r = out["by_lang"]["ru"]
    assert r["n_say"] == 2 and r["layer"] in dirs["layers"] and r["alpha"] in (1, 2)
    assert "damage_native" in r and "damage_en" in r and "est" in out["h15"]


def test_h18_statistic():
    from xl.study import mech as M
    def rows_for(gain_l):
        out = []
        for e in range(30):
            for lang, g in (("en", 4.0), ("ru", gain_l)):
                for w, gold, other in (("A", "x", "y"), ("B", "y", "x")):
                    out.append({"fact_id": f"f{e}", "entity": f"e{e}", "q_lang": lang, "fmt": "F3", "template": 0,
                                "condition": "closed", "world": w, "changed": True, "gold": gold, "other": other,
                                "lp_gold_l": g / 4 + 0.01 * (e % 3), "lp_other_l": -g / 4,
                                "lp_gold": g / 4, "lp_other": -g / 4})
        return out
    r = M.h18_statistic([rows_for(1.0), rows_for(2.0), rows_for(1.2)])
    # ES = Δ(ru) / Δ(en): about 0.25, 0.5, 0.3 -> peak 50 points at the middle checkpoint, final ~30
    assert r["peak_index"] == 1 and r["peak_before_last"]
    assert r["est"] > 15 and r["supported"]


def test_m10_driver(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    nb, dff = M.n_blocks(m), m.config.intermediate_size
    calls = []

    def delta(S_, path, kind):
        g = torch.Generator().manual_seed(int(path))
        return {(l, "down_proj"): torch.randn(m.config.hidden_size, dff, generator=g) * (int(path) + 1)
                for l in range(nb)}
    out = M.m10_dynamics(S, [(10, "1"), (20, "2"), (40, "3")], lambda S_, p: m, delta=delta,
                         battery=lambda S_, mm, step, p: calls.append(step) or {"ok": 1},
                         m1_items=make_items(tok, "ru", 2), lape={"en": {0: [1, 2]}},
                         m2=lambda S_, mm, step: {"step": step}, m2_fracs=(0.25, 1.0))
    assert calls == [10, 20, 40]
    recs = out["ckpts"]
    assert recs[-1]["top1_in_place"] == 1.0 and set(recs[0]["dw_band"]) == {"low", "mid", "high"}
    assert [r.get("m2", {}).get("step") for r in recs] == [10, None, 40]
    assert "en" in recs[0]["lape"] and "ru" in recs[0]["found"]


# ------------------------------------------------------------------------------------------------ Wang
def test_wang_block_step_and_jacobian_chain(tiny):
    from xl.study import mech as M
    from xl.modeling import layers
    m, tok, S = tiny
    nb = M.n_blocks(m)
    p = make_items(tok, "ru", 1)[0]["prompt"]
    P = len(p) - 1
    H = M.run(m, [p], S["pad"], grab=range(nb))["states"][0]
    kv = M._prefix_cache(m, p[:-1], 1, nb - 1)
    for l in (2, nb - 1):
        o = M._block_step(m, layers(m)[l], H[l - 1][None, None], P, kv, l)
        assert torch.allclose(o[0, 0], H[l], atol=1e-4)
    n_lo = nb - 4
    got = {n: W for n, W, h, z in M.wang_item_jacobians(S, m, p, n_lo)}
    assert sorted(got) == list(range(n_lo, nb - 1))

    def f(h):
        x = h[None, None]
        for l in range(n_lo + 1, nb):
            x = M._block_step(m, layers(m)[l], x, P, kv, l)
        return x[0, 0]
    with torch.enable_grad():
        J = torch.autograd.functional.jacobian(f, H[n_lo].clone())
    assert torch.allclose(got[n_lo], J, atol=1e-4, rtol=1e-3)


def test_wang_shortcut_identity_on_its_fit_item(tiny):
    """beta = 1 and the fit item = the test item: W h + b = z exactly, so the shortcut reproduces the model."""
    from xl.study import mech as M
    m, tok, S = tiny
    nb = M.n_blocks(m)
    its = make_items(tok, "ru", 3) + make_items(tok, "en", 3)
    base = M.score_items(S, m, its)
    for k, it in enumerate(its):                              # make every item correct (gold = the model's answer)
        it["gold"] = it["sem"][int(base["pt"][k])]
    for lang in ("ru", "en"):
        one = [it for it in its if it["q_lang"] == lang][:1]
        r = M.wang_shortcut(S, m, one, one, one, n_range=[nb - 3, nb - 2], betas=[1.0], m_grid=(1,))
        assert r["by_lang"][lang]["shortcut"]["est"] == 1.0 and r["by_lang"][lang]["base"]["est"] == 1.0
    r = M.wang_shortcut(S, m, its, its, its, n_range=[nb - 2], betas=[0.5, 1.0], m_grid=(1, 2))
    assert set(r["by_lang"]) == {"ru", "en"} and "ru" in r["clc"] and r["n_fit_correct"] == 6


# ------------------------------------------------------------------------------------------------ ECLeKTic
def test_eclektic_and_lpi_smoke(tiny):
    from xl.study import mech as M
    m, tok, S = tiny
    src = make_items(tok, "en", 4)
    tgt = make_items(tok, "ru", 4)
    nb = M.n_blocks(m)
    r = M.eclektic_analysis(S, m, tgt, src, {"find_layer": 4, "say_layer": nb - 2,
                                             "say_vecs": {"*": torch.zeros(m.config.hidden_size)}})
    assert "ru" in r["m1"] and "ru" in r["lpi"] and r["m2"]["all"]["n"] == 4


def test_tiny28_depth_conventions():
    if not os.path.isdir(TINY28):
        pytest.skip("tiny28 missing")
    from xl.study import mech as M
    assert M.depth_layer(28, 0.5) == 14 and M.layer_span(28, 0.4, 0.6) == list(range(11, 18))
    assert [L for L in M.layer_span(28, 0.7, 1.0)] == list(range(20, 28))      # Lu's 20-27 of 28
    assert M.depth_ks(28) == [0, 4, 8, 12, 16, 20, 24, 28]
    assert M.depth_ks(32)[0] == 0 and M.depth_ks(32)[-1] == 32 and len(M.depth_ks(32)) == 8
