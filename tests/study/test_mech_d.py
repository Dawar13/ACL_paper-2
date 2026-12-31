"""CPU tests for the v5 Part D additions to xl/study/mech.py: D2 (found / unsaid, H1, causal tests with dev layer
choice and placebo), D4 (fact clustering, silhouettes, PCA panels, M4 on given states) and the D5 additions to M10
(checkpoint thinning, top-1% stability, LPI / ΔLPI per checkpoint). Tiny random Qwen2 model of tests/study/test_mech.py.
"""
import json
import os

import numpy as np
import pytest
import torch

try:                                                   # the tiny-model fixtures of test_mech.py (reused, not copied)
    from tests.study.test_mech import EN, TINYQ, make_items, tiny  # noqa: F401
except ImportError:                                    # pragma: no cover  (pytest rootdir-relative import)
    from study.test_mech import EN, TINYQ, make_items, tiny  # noqa: F401

from xl.study import mech as M

needs_tiny = pytest.mark.skipif(not os.path.isdir(TINYQ), reason="tiny models not available")


# ------------------------------------------------------------------------------------------------ helpers
def _set_gold(S, m, items, every=3):
    """Make items k % every == 0 right (gold = the model's F3 prediction) and the others wrong (gold = another value)."""
    base = M.score_items(S, m, items)
    for k, it in enumerate(items):
        pred = it["sem"][int(base["pt"][k])]
        it["gold"] = pred if k % every == 0 else next(v for v in it["sem"] if v != pred)
    return items


def _copy_as(items, lang):
    return [dict(it, q_lang=lang, a_lang=lang) for it in items]


def _all_found(items):
    return {M._d2_key(it): {"found": True, "f3": True, "f3_w": {}} for it in items}


def _row(fid, ent, lang, world, fmt, ok, rel="r1"):
    return {"fact_id": fid, "entity": ent, "relation": rel, "q_lang": lang, "world": world, "template": 0,
            "condition": "closed", "fmt": fmt, "correct": ok, "changed": True}


# ------------------------------------------------------------------------------------------------ D2 labels, H1
def test_d2_labels_paired_found_and_unsaid():
    rows = []
    # f1: F4 right in A and B, F3 wrong in A -> found, unsaid
    rows += [_row("f1", "e1", "ru", w, "F4", True) for w in "AB"]
    rows += [_row("f1", "e1", "ru", "A", "F3", False), _row("f1", "e1", "ru", "B", "F3", True)]
    # f2: F4 right in A only -> not found (paired), F3 wrong -> a failure that is not unsaid
    rows += [_row("f2", "e2", "ru", "A", "F4", True), _row("f2", "e2", "ru", "B", "F4", False)]
    rows += [_row("f2", "e2", "ru", w, "F3", False) for w in "AB"]
    # f3: everything right -> f3 paired right, found, not unsaid
    rows += [_row("f3", "e3", "ru", w, f, True) for w in "AB" for f in ("F3", "F4")]
    # native: world A only -> single-world label
    rows += [_row("n1", "e4", "ru", "A", "F4", True), _row("n1", "e4", "ru", "A", "F3", False)]
    rows += [_row("f1", "e1", "ru", "A", "F1", False)]                      # other formats are ignored
    lab = M.d2_labels(rows)
    k = lambda f: (f, "ru", 0, "closed")                                    # noqa: E731
    assert lab[k("f1")]["kind"] == "paired" and lab[k("f1")]["found"] and lab[k("f1")]["unsaid"]
    assert lab[k("f1")]["f3_w"] == {"A": False, "B": True} and lab[k("f1")]["f3_wrong"]
    assert not lab[k("f2")]["found"] and not lab[k("f2")]["unsaid"] and lab[k("f2")]["f3_wrong"]
    assert lab[k("f3")]["f3"] and not lab[k("f3")]["unsaid"]
    assert lab[k("n1")]["kind"] == "single" and lab[k("n1")]["unsaid"]


def test_d2_h1_share_and_pooling():
    labels = {}
    for i in range(8):                                   # ru: 8 F3 failures, 6 unsaid
        labels[(f"r{i}", "ru", 0, "closed")] = {"fact_id": f"r{i}", "entity": f"E{i}", "q_lang": "ru", "kind": "paired",
                                                "f3": False, "found": i < 6, "unsaid": i < 6, "f3_wrong": True}
    for i in range(4):                                   # hi: 2 right, 2 failures, none unsaid
        labels[(f"h{i}", "hi", 0, "closed")] = {"fact_id": f"h{i}", "entity": f"E{i}", "q_lang": "hi", "kind": "paired",
                                                "f3": i < 2, "found": False, "unsaid": False, "f3_wrong": i >= 2}
    for i in range(3):                                   # en: excluded from the pooled share
        labels[(f"e{i}", "en", 0, "closed")] = {"fact_id": f"e{i}", "entity": f"E{i}", "q_lang": "en", "kind": "paired",
                                                "f3": False, "found": True, "unsaid": True, "f3_wrong": True}
    dumped = []
    out = M.d2_h1(labels, S={"dump": lambda n, r, **t: dumped.append((n, len(r)))}, name="d2_T1_labels")
    assert out["by_lang"]["ru"]["unsaid_share"]["est"] == pytest.approx(0.75)
    assert out["by_lang"]["ru"]["n_f3_wrong"] == 8 and out["by_lang"]["hi"]["n_f3_wrong"] == 2
    assert out["by_lang"]["hi"]["unsaid_share"]["est"] == 0.0 and out["by_lang"]["hi"]["f3"]["est"] == 0.5
    assert out["pooled"]["langs"] == ["hi", "ru"] and out["pooled"]["n_f3_wrong"] == 10
    lo, hi = out["pooled"]["unsaid_share"]["lo"], out["pooled"]["unsaid_share"]["hi"]
    assert lo <= out["pooled"]["unsaid_share"]["est"] <= hi
    assert out["pooled"]["h1_supported"] == (lo > 0.5)
    assert dumped == [("d2_T1_labels", 15)]


def test_d2_choose_rule():
    grid = [{"layer": 0, "rescue": 0.9, "flip": 0.5}, {"layer": 2, "rescue": 0.4, "flip": 0.05},
            {"layer": 4, "rescue": 0.4, "flip": 0.0}, {"layer": 6, "rescue": 0.3, "flip": 0.0}]
    best, valid = M._d2_choose(grid, 0.05)
    assert valid and best["layer"] == 4                       # 0.40 - 0.00 beats 0.40 - 0.05; layer 0 fails the limit
    best, valid = M._d2_choose([{"layer": 0, "rescue": 0.9, "flip": 0.5}, {"layer": 2, "rescue": 0.45, "flip": 0.1}],
                               0.05)
    assert not valid and best["layer"] == 0                   # none passes: best overall, marked invalid
    assert M._d2_choose([{"layer": 0, "rescue": None, "flip": None}], 0.05) == (None, False)


def test_d2_match_by_relation():
    items = [{"relation": "a" if k % 2 else "b"} for k in range(20)]
    u = [0, 1, 2, 3]
    c = list(range(4, 20))
    us, cs = M._d2_match(items, u, c, 4, 4, "t")
    assert sorted(us) == u and len(cs) == 4 and not set(cs) & set(us)
    assert sorted(items[k]["relation"] for k in us) == sorted(items[k]["relation"] for k in cs)
    us2, cs2 = M._d2_match(items, u, c, 4, 4, "t")
    assert (us, cs) == (us2, cs2)                             # seeded
    _, cs3 = M._d2_match(items, u, c, 2, 50, "t")             # asks for more than exist: all correct items, no repeat
    assert sorted(cs3) == c


def test_d2_cost_counts():
    c = M.d2_cost(600, 600, 6, 28, n_lu=8, n_steer=9)
    assert c["dev_transplant"] == len(M._d2_grid(0, 27, 2)) * 40 * 6
    assert c["dev_lu_say"] == 4 * 2 * 40 * 6 and c["dev_steer"] == 5 * 3 * 40 * 6
    assert c["total"] == sum(v for k, v in c.items() if k != "total")


# ------------------------------------------------------------------------------------------------ D2 causal (tiny)
@needs_tiny
def test_d2_identical_source_rescues_and_flips_nothing(tiny):
    m, tok, S = tiny
    ru = _set_gold(S, m, make_items(tok, "ru", 24))
    src = _copy_as(ru, "en")                                  # the "EN run" is the very same prompt
    dumped = []
    S2 = dict(S, dump=lambda n, r, **t: dumped.append((n, r)))
    nb = M.n_blocks(m)
    tv = {"layers": [nb - 3, nb - 2, nb - 1], "vec": {"*": torch.zeros(3, m.config.hidden_size)}}
    dirs = {"layers": [nb - 2, nb - 1], "dirs": {"ru": torch.zeros(2, m.config.hidden_size)}}
    out = M.d2_causal(S2, m, ru, src, arm="T1", labels=_all_found(ru), tests=M.D2_TESTS, tv=tv, dirs=dirs,
                      dev_frac=0.5, seed=7, return_rows=True)
    for t in M.D2_TESTS:
        r = out["tests"][t]
        assert r["status"] == "ok" and r["valid"], (t, r)
        assert r["rescue"]["est"] == 0.0 and r["flip"]["est"] == 0.0, t
        assert all(g["rescue"] == 0.0 and g["flip"] == 0.0 for g in r["grid"]), t
        assert r["net_rescue"]["est"] == pytest.approx(-r["placebo"]["est"])
    # grid: every 2nd block, always the last; Lu: every 2nd of tv's blocks x 2 scales; steer: x 3 alphas
    assert [g["layer"] for g in out["tests"]["transplant"]["grid"]] == M._d2_grid(0, nb - 1, 2)
    assert len(out["tests"]["lu_say"]["grid"]) == 2 * 2 and len(out["tests"]["steer"]["grid"]) == 1 * 3
    n_u = sum(c["unsaid"] for c in out["counts"].values())
    n_c = sum(c["correct"] for c in out["counts"].values())
    assert n_u == 16 and n_c == 8 and out["langs"] == ["ru"]
    assert dumped and dumped[0][0] == "d2_T1" and len(dumped[0][1]) == len(out["rows"])
    json.dumps({k: v for k, v in out.items() if k != "rows"})          # the summary is JSON-able
    json.dumps(dumped[0][1])
    assert {r["set"] for r in out["rows"]} == {"unsaid", "correct"}


@needs_tiny
def test_d2_transplant_equals_m2_find_patch_and_placebo(tiny):
    """The transplant (Dumas et al. §4.1: last-token residual after block j, source -> target, one block) must equal the
    existing M2 find patch (mech.find_edits) at the chosen block; the placebo must be the same patch from the donor."""
    m, tok, S = tiny
    ru = _set_gold(S, m, make_items(tok, "ru", 24))
    en = make_items(tok, "en", 24)
    for a, b in zip(en, ru):
        a["gold"] = b["gold"]
    out = M.d2_causal(S, m, ru, en, arm="T1", labels=_all_found(ru), tests=("transplant",), dev_frac=0.5, seed=3,
                      return_rows=True)
    res = out["tests"]["transplant"]
    L = res["chosen"]["layer"]
    rows = [r for r in out["rows"] if r["test"] == "transplant"]
    byf = {it["fact_id"]: it for it in ru}
    enf = {it["fact_id"]: it for it in en}
    ks = [r["fact_id"] for r in rows]
    its = [byf[f] for f in ks]
    ref = M.score_items(S, m, its, edits=M.find_edits(S, m, [enf[f]["prompt"] for f in ks], L))
    for j, r in enumerate(rows):
        if r["set"] == "unsaid":
            assert r["rescued"] == float(ref["ct"][j])
        else:
            assert r["flipped"] == float(not ref["ct"][j])
    U = [r for r in rows if r["set"] == "unsaid" and r["donor"] is not None]
    assert U
    for r in U:                                             # donor: different entity, same relation, different gold
        d = enf[r["donor"]]
        assert d["entity"] != r["entity"] and d["relation"] == r["relation"] and d["gold"] != r["gold"]
    pl = M.score_items(S, m, [byf[r["fact_id"]] for r in U],
                       edits=M.find_edits(S, m, [enf[r["donor"]]["prompt"] for r in U], L))
    assert [r["placebo"] for r in U] == [float(x) for x in pl["ct"]]
    assert all(r["net"] == r["rescued"] - r["placebo"] for r in U)
    # bookkeeping: the forward passes counted equal base + source + dev grid + test + placebo
    n_dev = sum(c["dev_unsaid"] + c["dev_correct"] for c in out["counts"].values())
    n_test = sum(c["test_unsaid"] + c["test_correct"] for c in out["counts"].values())
    assert out["cost"]["item_passes"] == len(ru) + len(en) + len(res["grid"]) * n_dev + n_test + res["n_placebo"]
    assert out["cost"]["capture_prompts"] == len(en)


@needs_tiny
def test_d2_entity_read_equals_m2_read_edits(tiny):
    m, tok, S = tiny
    ru = _set_gold(S, m, make_items(tok, "ru", 24))
    en = make_items(tok, "en", 24)
    for a, b in zip(en, ru):
        a["gold"] = b["gold"]
    out = M.d2_causal(S, m, ru, en, arm="T1", labels=_all_found(ru), tests=("entity_read",), dev_frac=0.5, seed=5,
                      return_rows=True)
    res = out["tests"]["entity_read"]
    assert res["status"] in ("ok", "no valid layer") and out["skipped"].get("entity_read untestable", 0) == 0
    L = res["chosen"]["layer"]
    rows = [r for r in out["rows"] if r["test"] == "entity_read"]
    byf, enf = {it["fact_id"]: it for it in ru}, {it["fact_id"]: it for it in en}
    its = [byf[r["fact_id"]] for r in rows]
    srcs = [enf[r["fact_id"]] for r in rows]
    plan, bad = M.read_plan(S, its, srcs)
    assert not bad
    ed = M.read_edits(S, m, [s["prompt"] for s in srcs], [p["src_pos"] for p in plan], [p["pos"] for p in plan], L)
    ref = M.score_items(S, m, its, edits=ed)
    for j, r in enumerate(rows):
        assert (r["rescued"] if r["set"] == "unsaid" else 1.0 - r["flipped"]) == float(ref["ct"][j])


@needs_tiny
def test_d2_native_single_world_and_mean_transplant(tiny):
    """labels=None (native facts, one world): unsaid = F4 right and F3 wrong in this pass. transplant_mean averages
    the other languages' source runs; with every source identical to the target it changes nothing."""
    m, tok, S = tiny
    ru = make_items(tok, "ru", 20)
    base = M.score_items(S, m, ru)
    src = _copy_as(ru, "en") + _copy_as(ru, "de")
    out = M.d2_causal(S, m, ru, src, arm="parent", labels=None, tests=("transplant",), mean_langs=("en", "de"),
                      dev_frac=0.5, n_dev=40, n_test=150, seed=11)
    want_u = int(np.sum(base["ce"] & ~base["ct"]))
    want_c = int(np.sum(base["ct"]))
    assert out["counts"]["ru"]["unsaid"] == want_u and out["counts"]["ru"]["correct"] == want_c
    for t in ("transplant", "transplant_mean"):
        r = out["tests"][t]
        if want_u and r.get("rescue"):
            assert r["rescue"]["est"] == 0.0
        if r.get("flip") and r["flip"]["est"] is not None:
            assert r["flip"]["est"] == 0.0


@needs_tiny
def test_d2_lu_and_steer_smoke_with_real_vectors(tiny):
    m, tok, S = tiny
    ru = _set_gold(S, m, make_items(tok, "ru", 24))
    en = make_items(tok, "en", 24)
    for a, b in zip(en, ru):
        a["gold"] = b["gold"]
    tv = M.lu_translation_vectors(S, m, en + ru, per_lang=True)
    S2 = dict(S, flores={"dev": {"eng_Latn": ["The cat sat on the mat.", "It rained all day."],
                                 "rus_Cyrl": ["Кошка сидела на коврике.", "Весь день шёл дождь."]}})
    dirs = M.language_directions(S2, m, ["ru"])
    out = M.d2_causal(S, m, ru, en, arm="T1", labels=_all_found(ru), tests=("lu_say", "steer"), tv=tv, dirs=dirs,
                      dev_frac=0.5, seed=9, return_rows=True)
    for t, lay in (("lu_say", tv["layers"]), ("steer", dirs["layers"])):
        r = out["tests"][t]
        assert r["status"] in ("ok", "no valid layer") and r["chosen"]["layer"] in lay
        assert r["n_placebo"] == r["n_test_unsaid"]           # vector tests: a random direction for every item
        assert {"rescue", "placebo", "net_rescue", "flip", "by_lang"} <= set(r)
    v = tv["vec"]["ru"][0]
    rv = M._rand_like(v, 1, "x")
    assert float(rv.norm()) == pytest.approx(float(v.norm()), rel=1e-5) and not torch.allclose(rv, v)
    assert torch.equal(rv, M._rand_like(v, 1, "x"))


@needs_tiny
def test_d2_found_items_and_base_rows_to_labels(tiny):
    """T3 on EN questions: the found slot holds the training-language (RU) labels; F4 = ranking among them."""
    m, tok, S = tiny
    en_a, ru_a = make_items(tok, "en", 6), make_items(tok, "ru", 6)
    fi = M.d2_found_items(S, en_a, ru_a, "ru")
    assert len(fi) == 6 and fi[0]["found_lang"] == "ru" and fi[0]["q_lang"] == "en"
    r = M.score_items(S, m, fi)
    ref = M.score_items(S, m, [dict(it, cands=li["cands"], cands_en=li["cands"]) for it, li in zip(en_a, ru_a)])
    assert np.array_equal(r["ce"], ref["ct"])
    ref_t = M.score_items(S, m, en_a)
    assert np.array_equal(r["ct"], ref_t["ct"])
    # two worlds -> paired labels -> H1, no forward pass beyond the base rows
    en_b = [dict(it, world="B", gold=EN[(k + 1) % 5]) for k, it in enumerate(make_items(tok, "en", 6))]
    ru_b = [dict(it, world="B", gold=EN[(k + 1) % 5]) for k, it in enumerate(make_items(tok, "ru", 6))]
    rows = M.d2_base_rows(S, m, fi) + M.d2_base_rows(S, m, M.d2_found_items(S, en_b, ru_b, "ru"))
    assert {r_["found_lang"] for r_ in rows} == {"ru"}
    lab = M.d2_labels(rows)
    assert len(lab) == 6 and all(v["kind"] == "paired" for v in lab.values())
    rb = M.score_items(S, m, M.d2_found_items(S, en_b, ru_b, "ru"))
    for k, it in enumerate(fi):
        v = lab[M._d2_key(it)]
        assert v["found"] == bool(r["ce"][k] and rb["ce"][k]) and v["f3"] == bool(r["ct"][k] and rb["ct"][k])
    h1 = M.d2_h1(lab, pool_exclude=())
    assert h1["by_lang"]["en"]["n"] == 6


# ------------------------------------------------------------------------------------------------ D4
def test_silhouette_matches_sklearn():
    from sklearn.metrics import silhouette_samples, silhouette_score
    g = torch.Generator().manual_seed(0)
    X = torch.randn(30, 5, generator=g)
    X[:10] += 3
    lab = [k % 3 for k in range(30)]
    lab2 = [0] * 10 + [1] * 10 + [2] * 9 + [3]                    # one singleton cluster (silhouette 0)
    D = torch.cdist(X.double(), X.double())
    for lb in (lab, lab2):
        s = M._silhouette(D, lb)
        assert np.allclose(s, silhouette_samples(D.numpy(), lb, metric="precomputed"), atol=1e-10)
        assert float(np.mean(s)) == pytest.approx(silhouette_score(D.numpy(), lb, metric="precomputed"), abs=1e-10)
    assert np.isnan(M._silhouette(D, [0] * 30)).all()


def test_pca2_matches_svd_and_sign():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(40, 6, generator=g) @ torch.diag(torch.tensor([5.0, 3.0, 1.0, 0.5, 0.2, 0.1]))
    c, ev = M._pca2(X)
    c2, _ = M._pca2(-X)                                         # sign fixed by the loadings: flipped data, flipped coords
    assert torch.allclose(c, -c2, atol=1e-4)
    Xc = X - X.mean(0)
    assert torch.allclose(c.abs(), (Xc @ torch.linalg.svd(Xc, full_matrices=False)[2][:2].T).abs(), atol=1e-4)
    assert 0 < ev[1] <= ev[0] <= 1


def _d4_items(tok, n, langs=("en", "de", "ru")):
    out = {}
    base_en, base_ru = make_items(tok, "en", n), make_items(tok, "ru", n)
    for lang in langs:
        out[lang] = _copy_as(base_en if lang == "en" else base_ru, lang)
    return out


@needs_tiny
def test_d4_synthetic_states_fact_vs_language(tiny):
    m, tok, S = tiny
    nb, d = M.n_blocks(m), m.config.hidden_size
    by = _d4_items(tok, 10)
    by["hi"] = []                                               # a language without items is dropped and listed
    use = ["en", "de", "ru"]
    facts = sorted({it["fact_id"] for it in by["en"]})
    its = [next(it for it in by[l] if it["fact_id"] == f) for f in facts for l in use]
    g = torch.Generator().manual_seed(2)
    fv = {f: torch.randn(d, generator=g) * 5 for f in facts}
    lv = {l: torch.randn(d, generator=g) * 5 for l in use}
    noise = torch.randn(len(its), nb, d, generator=g) * 0.1
    H_fact = torch.stack([fv[it["fact_id"]] for it in its])[:, None].expand(-1, nb, -1) + noise
    H_lang = torch.stack([lv[it["q_lang"]] for it in its])[:, None].expand(-1, nb, -1) + noise
    dumped = []
    S2 = dict(S, dump=lambda n_, r, **t: dumped.append((n_, len(r))))
    a = M.d4_fact_clustering(S2, m, by, arm="native", langs=("en", "de", "ru", "hi"), states=H_fact, curve_step=2,
                             probe_layers=[2, 4])
    b = M.d4_fact_clustering(S, m, by, arm="T1", langs=("en", "de", "ru", "hi"), states=H_lang, curve_step=2, m4=False,
                             return_rows=True)
    assert a["langs"] == use and a["missing_langs"] == ["hi"] and a["n_facts"] == 10 and a["n_items"] == 30
    assert a["curves"]["layers"] == M._d2_grid(0, nb - 1, 2)
    assert min(a["curves"]["s_fact"]) > 0.8 and max(a["curves"]["s_lang"]) < 0.1 and min(a["curves"]["nn_fact"]) == 1
    assert min(b["curves"]["s_lang"]) > 0.8 and max(b["curves"]["s_fact"]) < 0.1 and min(b["curves"]["nn_lang"]) == 1
    assert all(ci["lo"] <= ci["est"] <= ci["hi"] for ci in a["curves_ci"]["diff"])
    assert set(a["s_fact_by_lang"]) == set(use)
    pl = a["pca"]["layers"]
    assert pl == [M.depth_layer(nb, 0.1), M.depth_layer(nb, 0.5), M.depth_layer(nb, 0.9)]
    assert len(a["pca"]["panels"][str(pl[0])]["x"]) == 30 and a["pca"]["lang"][:3] == use
    assert "probe" in a["m4"] and set(a["m4"]["probe"]) == {"2", "4"} and "ci" in a["m4"]["probe"]["2"]["ru"]
    assert "pca" not in a["m4"]                                 # D4 draws its own panels
    json.dumps(a)
    names = [n_ for n_, _ in dumped]
    assert ("d4_native", 30 * len(a["curves"]["layers"])) in dumped and "d4_native_m4_probe" in names
    cmp_ = M.d4_compare([{**r} for r in _rows_from(a, its)], _rows_from(b, its), key="s_fact")
    assert all(v["paired"] and v["est"] > 0.5 for v in cmp_.values())
    rows_b = b["rows"]                                          # the dumped per-item rows, returned on request
    assert "rows" not in a and len(rows_b) == 30 * len(b["curves"]["layers"])
    assert {"fact_id", "entity", "q_lang", "layer", "s_fact", "s_lang", "diff", "nn_fact", "nn_lang"} <= set(rows_b[0])
    cmp2 = M.d4_compare(_rows_from(a, its), rows_b, key="s_fact")
    assert all(v["paired"] and v["est"] > 0.5 for v in cmp2.values())


def _rows_from(res, its):
    """Synthetic d4 rows from a result's curve (one value per item and block) for d4_compare."""
    out = []
    for j, l in enumerate(res["curves"]["layers"]):
        for it in its:
            out.append({"fact_id": it["fact_id"], "entity": it["entity"], "q_lang": it["q_lang"], "layer": l,
                        "s_fact": res["curves"]["s_fact"][j], "diff": res["curves"]["diff"][j]})
    return out


def test_d4_compare_paired_and_two_sample():
    ra = [{"fact_id": f"f{i}", "entity": f"E{i}", "q_lang": "en", "layer": 0, "diff": 0.5 + 0.01 * i} for i in range(10)]
    rb = [{**r, "diff": r["diff"] - 0.2} for r in ra]
    out = M.d4_compare(ra, rb)
    assert out["0"]["paired"] and out["0"]["est"] == pytest.approx(0.2)
    rc = [{**r, "entity": f"X{i}", "fact_id": f"x{i}"} for i, r in enumerate(rb)]
    out2 = M.d4_compare(ra, rc)
    assert not out2["0"]["paired"] and out2["0"]["est"] == pytest.approx(0.2)


@needs_tiny
def test_d4_forward_and_m4_states_equivalence(tiny):
    """d4 with a real forward pass; m4_geometry on given states equals m4_geometry with its own forward pass."""
    m, tok, S = tiny
    by = _d4_items(tok, 8, langs=("en", "ru"))
    r = M.d4_fact_clustering(S, m, by, arm="T1", langs=("en", "ru"), m4=False)
    nb = M.n_blocks(m)
    assert r["curves"]["layers"] == list(range(nb)) and len(r["curves"]["s_fact"]) == nb
    en, ru = by["en"], by["ru"]
    a = M.m4_geometry(S, m, en, ru, probe_layers=[2, 4], bridge_layer=4)
    b = M.m4_geometry(S, m, en, ru, probe_layers=[2, 4], bridge_layer=4,
                      states=(M.final_states(S, m, en), M.final_states(S, m, ru)))
    assert a["mvl"] == b["mvl"] and a["probe"] == b["probe"] and a["pca"]["panels"] == b["pca"]["panels"]
    with pytest.raises(ValueError):
        M.m4_geometry(S, m, en, ru, states=(M.final_states(S, m, en[:3]), M.final_states(S, m, ru)))


# ------------------------------------------------------------------------------------------------ D5 (M10)
@needs_tiny
def test_m10_every_20_steps_and_top1_stability(tiny):
    m, tok, S = tiny
    nb, dff, d = M.n_blocks(m), m.config.intermediate_size, m.config.hidden_size
    calls = []

    def delta(S_, path, kind):
        g = torch.Generator().manual_seed(int(path) % 3)          # steps 30 and 60 share the same ΔW
        return {(l, "down_proj"): torch.randn(d, dff, generator=g) for l in range(nb)}
    ck = [(s, str(s)) for s in (10, 20, 30, 40, 50, 60)]
    out = M.m10_dynamics(S, ck, lambda S_, p: m, delta=delta, every=20,
                         battery=lambda S_, mm, step, p: calls.append(step) or {"ok": 1})
    assert calls == [20, 40, 60] and out["steps"] == [20, 40, 60] and out["every"] == 20
    recs = out["ckpts"]
    assert recs[0]["top1_jaccard_prev"] is None and recs[-1]["top1_jaccard_final"] == 1.0
    assert set(recs[0]["dw_band"]) == {"low", "mid", "high"}
    out2 = M.m10_dynamics(S, ck[:5], lambda S_, p: m, delta=delta, every=20)
    assert out2["steps"] == [20, 40, 50]                          # the last checkpoint is always kept
    out3 = M.m10_dynamics(S, ck, lambda S_, p: m, delta=delta)    # every=None: all checkpoints (old behaviour)
    assert out3["steps"] == [10, 20, 30, 40, 50, 60]
    r30, r60 = out3["ckpts"][2], out3["ckpts"][5]
    assert r30["top1_jaccard_final"] == 1.0 and r30["top1_in_place"] == 1.0 and r60["top1_jaccard_prev"] < 1.0


def test_m10_lpi_curve():
    def rows(step_shift):
        out = []
        for i in range(6):
            for w in "AB":
                out.append({"fact_id": f"f{i}", "entity": f"E{i}", "q_lang": "ru", "world": w, "template": 0,
                            "condition": "closed", "fmt": "F3", "lp_gold_l": -2.0 - step_shift, "lp_gold_en": -1.0,
                            "same_label": False})
                out.append({**out[-1], "q_lang": "en"})
        return out
    parent = rows(0.0)
    res = M.m10_lpi_curve({20: rows(1.0), 40: rows(3.0)}, parent_rows=parent)
    assert set(res) == {"20", "40"} and set(res["20"]) == {"ru"}            # EN skipped
    assert res["20"]["ru"]["lpi"]["est"] == pytest.approx(-2.0) and res["40"]["ru"]["lpi"]["est"] == pytest.approx(-4.0)
    assert res["40"]["ru"]["delta_lpi"]["est"] == pytest.approx(-3.0)
    assert "delta_lpi" not in M.m10_lpi_curve({20: rows(1.0)})["20"]["ru"]
