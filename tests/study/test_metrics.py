"""Study v4 metrics: pairing, chance, chance-corrected / teacher-normalised, effect share, LPI, H2 pull, RMR (H21),
two barriers (H20), breakdowns, paired method differences, Holm, bootstrap reproducibility. Pure numpy, fast."""
import random

import numpy as np
import pytest

from xl.study import metrics as M

RELS = ["hq_country", "founding_city", "founding_year", "sport"]


def _rows(n_ent=12, langs=("en", "de"), fmt="F3", cond="closed", K=16, seed=0, p_correct=0.7, templates=2,
          lp=None, changed_only=False):
    """World-A rows (A model) and world-B rows (B model) as two lists, like two trained models' outputs."""
    rng = random.Random(seed)
    A, B = [], []
    for e in range(n_ent):
        for j, rel in enumerate(RELS):
            ch = j < 2 or changed_only
            for l in langs:
                for t in range(templates):
                    for w, out in (("A", A), ("B", B)):
                        r = {"fact_id": f"E{e}:{rel}", "entity": f"E{e}", "relation": rel, "changed": ch, "world": w,
                             "q_lang": l, "a_lang": l, "template": t, "fmt": fmt, "condition": cond,
                             "gold": "x", "correct": rng.random() < p_correct, "chance_p": 1.0 / K}
                        if lp is not None:
                            r.update(lp(e, rel, l, t, w))
                        out.append(r)
    return A, B


# ------------------------------------------------------------------ pairing
def test_pair_rows_joins_two_models_and_rejects_incomplete():
    A, B = _rows()
    pairs = M.pair_rows(A + B, True)
    assert len(pairs) == 12 * 2 * 2 * 2                       # entities x changed rels x langs x templates
    assert all(a["world"] == "A" and b["world"] == "B" and M._jkey(a) == M._jkey(b) for a, b in pairs)
    with pytest.raises(ValueError):
        M.pair_rows(A + B[1:], True)                       # B[0] is a changed fact
    with pytest.raises(ValueError):
        M.pair_rows(A + B + B[:1], True)


def test_paired_accuracy_matches_hand_computation():
    A, B = _rows(n_ent=5, langs=("de",), templates=1, seed=3)
    acc = M.accuracy(A + B)
    per_ent = {}
    for a in A:
        if not a["changed"]:
            continue
        b = next(x for x in B if M._jkey(x) == M._jkey(a))
        per_ent.setdefault(a["entity"], []).append(float(a["correct"] and b["correct"]))
    assert acc == pytest.approx(np.mean([np.mean(v) for v in per_ent.values()]))
    # Phase 1 aggregation (xl.metrics) agrees on the same rows
    from xl import metrics as XM
    assert 100 * acc == pytest.approx(XM.rate(A + B, True, "paired"))


# ------------------------------------------------------------------ bootstrap
def test_bootstrap_reproduces_with_same_seed_and_matches_phase1_draws():
    em = {f"E{i}": float(v) for i, v in enumerate(np.random.default_rng(1).random(40))}
    r1, r2 = M.boot_mean(em), M.boot_mean(em)
    assert r1 == r2
    assert M.boot_mean(em, seed=1) != r1
    assert r1["n_entities"] == 40 and r1["lo"] < r1["est"] < r1["hi"]
    from xl import metrics as XM
    ref = XM.boot_mean(em, draws=M.DRAWS, seed=M.SEED)
    assert 100 * r1["lo"] == pytest.approx(ref["lo"]) and 100 * r1["hi"] == pytest.approx(ref["hi"])
    # the defaults are the fixed §3 S values
    assert (M.DRAWS, M.SEED) == (2000, 270129)


def test_all_stats_in_one_call_share_draws():
    rng = np.random.default_rng(2)
    t = {"x": {f"E{i}": float(v) for i, v in enumerate(rng.random(30))}}
    t["y"] = dict(t["x"])
    r = M.boot_stats(t, {"x": lambda m: m["x"], "y": lambda m: m["y"], "d": lambda m: m["x"] - m["y"]}, keep=True)
    assert np.array_equal(r["x"]["samples"], r["y"]["samples"])
    assert r["d"]["lo"] == r["d"]["hi"] == 0.0


def test_method_differences_same_draws():
    A, B = _rows(seed=4)
    A2, B2 = _rows(seed=5)
    res = M.method_differences({"m1": A + B, "m2": A2 + B2, "m1copy": A + B}, ref="m1")
    assert res["diff:m1copy-m1"]["lo"] == res["diff:m1copy-m1"]["hi"] == 0.0
    d = res["diff:m2-m1"]
    assert d["est"] == pytest.approx(res["acc:m2"]["est"] - res["acc:m1"]["est"])
    assert res == M.method_differences({"m1": A + B, "m2": A2 + B2, "m1copy": A + B}, ref="m1")


# ------------------------------------------------------------------ chance
def test_chance_paired_uniform_scorer():
    A, B = _rows(K=16)
    sim, exact = M.chance(A + B, return_exact=True)
    assert exact == pytest.approx(1 / 256)
    assert sim == pytest.approx(exact, abs=0.002)
    assert M.chance(A + B) == sim                       # reproducible (fixed seed)
    a_only = M.chance(A, kind="any", return_exact=True)
    assert a_only[1] == pytest.approx(1 / 16)


def test_chance_by_language_differs_with_pool_size():
    A, B = _rows(langs=("en",), K=16)
    A2, B2 = _rows(langs=("de",), K=4)
    ch = M.chance_by_lang(A + B + A2 + B2)
    assert ch["en"] == pytest.approx(1 / 256, abs=0.002)
    assert ch["de"] == pytest.approx(1 / 16, abs=0.005)
    assert M.CHANCE_SIMS == 10000


def test_chance_corrected_and_teacher_normalised():
    assert M.chance_corrected(0.5, 0.0) == 0.5
    assert M.chance_corrected(0.25, 0.25) == 0.0
    assert M.chance_corrected(1.0, 0.25) == 1.0
    A, B = _rows(seed=7, p_correct=0.5)
    TA, TB = _rows(seed=8, p_correct=0.9, cond="teacher")
    r = M.teacher_normalised(A + B, TA + TB)
    acc, tacc = M.accuracy(A + B), M.accuracy(TA + TB)
    ch, cht = r["tn"]["chance"], r["tn"]["chance_teacher"]
    assert r["tn"]["est"] == pytest.approx(M.chance_corrected(acc, ch) / M.chance_corrected(tacc, cht))
    cc = M.cc_accuracy(A + B)
    assert cc["cc"]["est"] == pytest.approx(M.chance_corrected(acc, cc["cc"]["chance"]))


# ------------------------------------------------------------------ effect share
def _es_lp(e, rel, l, t, w):
    # s_A - s_B per fact: ℓ words 1, EN words on ℓ questions 2, EN/EN 4 (gold - other in each world = half of Δ)
    d_l = {"en": 4.0, "de": 1.0}[l] / 2
    d_en = {"en": 4.0, "de": 2.0}[l] / 2
    return {"lp_gold_l": -1.0, "lp_other_l": -1.0 - d_l, "lp_gold_en": -1.0, "lp_other_en": -1.0 - d_en}


def test_effect_share_found_said_unsaid():
    A, B = _rows(lp=_es_lp)
    r = M.effect_shares(A + B, "de")
    assert r["said"]["est"] == pytest.approx(0.25)
    assert r["found"]["est"] == pytest.approx(0.5)
    assert r["unsaid"]["est"] == pytest.approx(0.25)
    assert r["delta_en_en"]["est"] == pytest.approx(4.0)


def test_delta_is_s_of_model_A_minus_s_of_model_B():
    # world-A row: gold = a; world-B row: gold = b. s = lp(a) - lp(b).
    ra = {"fact_id": "f", "entity": "e", "changed": True, "world": "A", "q_lang": "de", "template": 0, "fmt": "F3",
          "condition": "closed", "lp_gold_l": -1.0, "lp_other_l": -3.0}           # model A: lp(a)=-1, lp(b)=-3
    rb = dict(ra, world="B", lp_gold_l=-2.0, lp_other_l=-2.5)                     # model B: lp(b)=-2, lp(a)=-2.5
    d = M.delta_values([ra, rb], "l")
    s_A, s_B = -1.0 - (-3.0), -2.5 - (-2.0)
    assert d["f"][1] == pytest.approx(s_A - s_B)


# ------------------------------------------------------------------ LPI
def _lpi_rows(shift, same_every=0):
    out = []
    for e in range(10):
        for l in ("en", "de"):
            for w in "AB":
                out.append({"fact_id": f"E{e}:r", "entity": f"E{e}", "relation": "sport", "changed": True, "world": w,
                            "q_lang": l, "template": 0, "fmt": "F3", "condition": "closed", "gold": "v",
                            "lp_gold_l": -2.0 + shift, "lp_gold_en": -2.0,
                            "same_label": bool(same_every and e % same_every == 0)})
    return out


def test_lpi_and_delta_lpi_and_label_filter():
    assert M.lpi(_lpi_rows(0.5))["est"] == pytest.approx(0.5)
    d = M.delta_lpi(_lpi_rows(-1.0), _lpi_rows(0.5))
    assert d["est"] == pytest.approx(-1.5)
    v = M.lpi_values(_lpi_rows(0.0, same_every=2))
    assert len(v) == 5 * 2                                # EN rows and same-label items excluded


def test_fact_specific_pull():
    taught = M.fact_specific_pull(_lpi_rows(-1.0), _lpi_rows(0.0), _lpi_rows(-0.25), _lpi_rows(0.0))
    assert taught["dlpi_taught"]["est"] == pytest.approx(-1.0)
    assert taught["dlpi_native"]["est"] == pytest.approx(-0.25)
    assert taught["pull"]["est"] == pytest.approx(-0.75)
    assert taught["pull"]["hi"] < 0


def test_category_shares_and_share_diff():
    before = [{"fact_id": f"f{i}", "entity": f"e{i}", "changed": True, "world": "A", "q_lang": "de", "template": 0,
               "fmt": "F1", "condition": "closed", "cat": "right-target" if i % 2 else "right-English"}
              for i in range(20)]
    after = [dict(r, cat="right-English") for r in before]
    sh = M.category_shares(before)
    assert sh["right-target"] == pytest.approx(0.5) and sh["en_share_of_right"] == pytest.approx(0.5)
    d = M.share_diff(after, before)
    assert d["diff"]["est"] == pytest.approx(0.5)


# ------------------------------------------------------------------ RMR (H21) and two barriers (H20)
def _fmt_rows(fmt, lang, p, K, seed, world_pair=True):
    rng = random.Random(seed)
    out = []
    for e in range(40):
        for w in ("AB" if world_pair else "A"):
            ok = rng.random() < p
            out.append({"fact_id": f"E{e}:r", "entity": f"E{e}", "relation": "sport", "changed": True, "world": w,
                        "q_lang": lang, "template": 0, "fmt": fmt, "condition": "closed", "correct": ok,
                        "chance_p": 1.0 / K})
    return out


def test_rmr_index():
    rows = (_fmt_rows("F7", "en", 1.0, 2, 1) + _fmt_rows("F7", "de", 1.0, 2, 2)
            + _fmt_rows("F1", "en", 1.0, 10**9, 3) + _fmt_rows("F1", "de", 0.0, 10**9, 4))
    for r in rows:
        if r["fmt"] == "F1":
            r["chance_p"] = 0.0
    res = M.rmr_index(rows, "de")
    assert res["recognition_share"]["est"] == pytest.approx(1.0)
    assert res["recall_share"]["est"] == pytest.approx(0.0)
    assert res["rmr"]["est"] == pytest.approx(1.0)
    # F1 run on the world-A model only
    rowsA = [r for r in rows if r["fmt"] == "F7" or r["world"] == "A"]
    assert M.rmr_index(rowsA, "de", recall_kind="any")["rmr"]["est"] == pytest.approx(1.0)


def test_two_barrier_decomposition():
    def mk(lang, rel, p, cond="closed", seed=0):
        rng = random.Random(seed)
        out = []
        for e in range(30):
            for w in "AB":
                out.append({"fact_id": f"E{e}:{rel}", "entity": f"E{e}", "relation": rel, "changed": True,
                            "world": w, "q_lang": lang, "template": 0, "fmt": "F3", "condition": cond,
                            "correct": rng.random() < p if 0 < p < 1 else bool(p), "chance_p": 0.0})
        return out
    rows = mk("en", "founding_year", 1) + mk("de", "founding_year", 1) + mk("en", "sport", 1) + mk("de", "sport", 0)
    teacher = [dict(r, condition="teacher", correct=True) for r in rows]
    res = M.two_barrier(rows, teacher, "de")
    assert res["reading_gap"]["est"] == pytest.approx(0.0)
    assert res["saying_gap"]["est"] == pytest.approx(1.0)


def test_breakdown_by_relation_and_answer_class():
    A, B = _rows(seed=9, changed_only=True)
    by_rel = M.breakdown(A + B, M.accuracy, "relation")
    assert set(by_rel) == set(RELS)
    by_cls = M.breakdown(A + B, M.accuracy, "answer_class")
    assert set(by_cls) == {"number", "proper", "common"}


# ------------------------------------------------------------------ Holm
def test_holm_matches_reference():
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}
    h = M.holm(p)
    # sorted: d .005*4=.02, a .01*3=.03, c .03*2=.06, b .04*1=.04 -> monotone .06
    assert h["d"]["p_adj"] == pytest.approx(0.02) and h["a"]["p_adj"] == pytest.approx(0.03)
    assert h["c"]["p_adj"] == pytest.approx(0.06) and h["b"]["p_adj"] == pytest.approx(0.06)
    assert [h[k]["reject"] for k in "dacb"] == [True, True, False, False]
    assert M.holm({"x": float("nan"), "y": 0.001})["y"]["reject"]
