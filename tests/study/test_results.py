"""Part C (scripts/study_results.py): the vectorised bootstrap and chance against xl.study.metrics, the slim loader,
folder discovery (31 Dec folders win a name clash; Part D names), the shared DX loaders, Holm with missing tests,
the verdict rules, teacher normalisation, the H2 native join, the Part G / Part M draw replicas, the transfer model
and a small end-to-end run on a synthetic results folder. CPU only."""
import gzip
import json
import math
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import study_results as SR                      # noqa: E402
from xl.study import metrics as M               # noqa: E402

FIELDS = ("est", "lo", "hi", "p_greater", "p_less", "p_two", "n_entities")


@pytest.fixture
def root(tmp_path):
    old = SR.ROOT
    SR.set_root(str(tmp_path))
    yield tmp_path
    SR.set_root(old)


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r)) + "\n")


def _pred(root, vm, name, rows):
    _write(os.path.join(str(root), vm, "x", "runs", "study", vm, "pred", name + ".jsonl.gz"), rows)


RELS = ("founding_year", "hq_country", "sport")


def _rows(world, p_right, seed, langs=("en", "de", "ru"), fmts=("F1", "F3", "F4"), condition="closed",
          n_ent=12, split="P1"):
    rng = random.Random(seed)
    out = []
    for e in range(n_ent):
        ent = f"Ent{e}"
        for ri, rel in enumerate(RELS):
            changed = (e + ri) % 3 != 0
            for l in langs:
                for fmt in fmts:
                    for t in (0, 1):
                        gold = f"{rel}-{world if changed else 'x'}-{e}"
                        r = {"model": "q7", "fact_id": f"{split}:{ent}:{rel}", "entity": ent, "relation": rel,
                             "changed": changed, "world": world, "q_lang": l, "a_lang": l, "template": t,
                             "condition": condition, "fmt": fmt, "gold": gold, "correct": rng.random() < p_right,
                             "chance_p": 0.0 if fmt == "F1" else 0.125, "options": [1, 2, 3]}
                        if fmt == "F3":
                            r.update(lp_gold_l=-rng.random() * 3, lp_other_l=-1 - rng.random() * 3,
                                     lp_gold_en=-rng.random() * 3, lp_other_en=-1 - rng.random() * 3,
                                     same_label=(l == "en"))
                        out.append(r)
    return out


# ------------------------------------------------------------------ bootstrap and chance = xl.study.metrics
def test_fboot_equals_metrics_boot_stats():
    rng = np.random.default_rng(1)
    a = {f"e{i}": float(rng.random()) for i in range(40)}
    b = {f"e{i}": float(rng.random()) for i in range(5, 47)}
    b["e9"] = float("nan")
    stats = {"diff": lambda m: m["a"] - m["b"], "ratio": lambda m: m["a"] / m["b"], "a": lambda m: m["a"]}
    for uni in ("intersection", "union"):
        ref = M.boot_stats({"a": a, "b": b}, stats, universe=uni)
        got = SR.fboot({"a": a, "b": b}, stats, universe=uni)
        for k in stats:
            for f in FIELDS:
                assert got[k][f] == pytest.approx(ref[k][f], rel=1e-12, abs=1e-12), (uni, k, f)


def test_fboot_null_and_empty():
    t = {f"e{i}": float(i % 2) for i in range(30)}
    r = SR.fboot({"x": t}, {"m": lambda d: d["x"]}, nulls={"m": 0.5}, keep=True)["m"]
    s = r["samples"]
    assert r["p_greater"] == pytest.approx((int((s <= 0.5).sum()) + 1) / (len(s) + 1))
    assert math.isnan(SR.fboot({"x": {}}, {"m": lambda d: d["x"]})["m"]["est"])


def test_method_differences_match_metrics():
    rows = {"T1": _rows("A", 0.6, 1) + _rows("B", 0.6, 2), "T4": _rows("A", 0.4, 3) + _rows("B", 0.4, 4)}
    rows = {k: [r for r in v if r["fmt"] == "F3" and r["q_lang"] == "de"] for k, v in rows.items()}
    ref = M.method_differences(rows, "T1")
    t = {k: M.table(v) for k, v in rows.items()}
    got = SR.fboot(t, {"diff:T4-T1": lambda d: d["T4"] - d["T1"], "acc:T4": lambda d: d["T4"]})
    for k in got:
        for f in FIELDS:
            assert got[k][f] == pytest.approx(ref[k][f], rel=1e-12, abs=1e-12)


def test_chance2_equals_metrics_chance_and_exact():
    rows = [r for r in _rows("A", 0.5, 5) + _rows("B", 0.5, 6) if r["fmt"] == "F3" and r["q_lang"] == "ru"]
    SR._CHANCE.clear()
    sim, ex = SR.chance2(rows, "correct", "paired")
    ref = M.chance(rows, "correct", True, "paired", return_exact=True)
    assert (sim, ex) == pytest.approx(ref, abs=1e-15)
    assert SR.chance2(list(rows), "correct", "paired") == (sim, ex)            # cached on the unit list
    assert SR.exact_chance2(rows, "correct", "paired") == pytest.approx(ex, abs=1e-12)
    wa = [r for r in rows if r["world"] == "A"]
    assert SR.chance2(wa, "correct", "any") == pytest.approx(M.chance(wa, "correct", True, "any", return_exact=True))
    f1 = [r for r in _rows("A", 0.5, 5) + _rows("B", 0.5, 6) if r["fmt"] == "F1"]
    assert SR.chance2(f1) == (0.0, 0.0)


def test_cell_tn_equals_metrics_teacher_normalised():
    rows = [r for r in _rows("A", 0.6, 7) + _rows("B", 0.6, 8) if r["fmt"] == "F3" and r["q_lang"] == "de"]
    trows = [dict(r, condition="teacher") for r in _rows("A", 0.9, 9) + _rows("B", 0.9, 10)
             if r["fmt"] == "F3" and r["q_lang"] == "de"]
    c, tab = SR.cell_stats(rows, "paired", "correct", (trows, "paired"))
    ref = M.teacher_normalised(rows, trows)
    assert c["tn"] == pytest.approx(ref["tn"]["est"], rel=1e-12)
    assert (c["tn_lo"], c["tn_hi"]) == pytest.approx((ref["tn"]["lo"], ref["tn"]["hi"]), rel=1e-12)
    assert c["acc"] == pytest.approx(M.accuracy(rows))
    assert set(c["by_class"]) == {"year", "proper", "common"} and set(c["by_relation"]) == set(RELS)
    assert c["by_class"]["year"]["acc"] == pytest.approx(
        M.accuracy([r for r in rows if r["relation"] == "founding_year"]))
    assert "tn" in c["by_relation"]["sport"]


def test_world_only_cell_and_view():
    rows = [r for r in _rows("A", 0.6, 11) if r["fmt"] == "F3"]
    assert SR.cell_kind(rows, "paired") == "acc_A"
    rr, kk = SR.view(rows + [dict(r, world="B") for r in rows], "acc_A")
    assert kk == "any" and {r["world"] for r in rr} == {"A"}


# ------------------------------------------------------------------ verdicts and Holm
def test_verdict_rules():
    assert SR.verdict_ci(0.1, 0.3, "above") == "supported"
    assert SR.verdict_ci(-0.3, -0.1, "above") == "refuted"
    assert SR.verdict_ci(-0.1, 0.3, "above") == "unclear"
    assert SR.verdict_ci(-0.3, -0.1, "below") == "supported"
    assert SR.verdict_ci(1.1, 1.4, "above", 1.0) == "supported"
    assert SR.verdict_ci(-0.3, -0.1, "nonzero") == "supported"
    assert SR.verdict_ci(-0.3, 0.1, "nonzero") == "unclear"
    assert SR.verdict_ci(None, 0.1, "above") == "unclear"
    assert SR.final_verdict("supported", False) == "unclear"
    assert SR.final_verdict("supported", True) == "supported"
    assert SR.final_verdict("refuted", False) == "refuted"
    assert SR.verdict_ci(-0.05, 0.08, "within", 0.1) == "supported"          # H11: equivalence inside ±10 points
    assert SR.verdict_ci(-0.05, 0.12, "within", 0.1) == "unclear"
    assert SR.verdict_ci(0.11, 0.3, "within", 0.1) == "refuted"


def test_holm_missing_tests_count_as_p1_with_m21():
    pv = {f"H{i}": None for i in range(1, 22)}
    pv.update(H2=0.001, H9=0.01)
    hz = M.holm(pv)
    assert hz["H2"]["p_adj"] == pytest.approx(0.021) and hz["H2"]["reject"]
    assert hz["H9"]["p_adj"] == pytest.approx(0.2) and not hz["H9"]["reject"]
    assert hz["H5"]["p_adj"] == 1.0 and not hz["H5"]["reject"]


# ------------------------------------------------------------------ loading and discovery
def test_slim_reader_dedup_nan_and_contrast(tmp_path):
    base = {"fmt": "F3", "fact_id": "P1:E:r", "entity": "E", "world": "A", "q_lang": "en", "template": 0,
            "condition": "closed", "correct": True, "lp_gold_l": -1.0, "options": [1, 2]}
    f9 = {"fmt": "F9", "fact_id": "P1:E:r", "entity": "E", "world": "A", "q_lang": "en", "template": 0,
          "condition": "closed", "correct": False, "yn_gold": 0.5, "yn_other": -0.2, "lp_gold_l": -2.0}
    p = tmp_path / "x.jsonl.gz"
    _write(str(p), [base, dict(base, correct=False),
                    json.dumps(dict(base, fmt="F4")).replace('"lp_gold_l": -1.0', '"lp_gold_l": NaN'), f9])
    st = {}
    rows = SR.read_rows([str(p)], st)
    assert len(rows) == 3 and st["x"]["rows_read"] == 4 and st["x"]["duplicates_replaced"] == 1
    f3 = [r for r in rows if r["fmt"] == "F3"][0]
    assert f3["correct"] is False and f3["lp_gold_l"] == -1.0 and "options" not in f3
    assert "lp_gold_l" not in [r for r in rows if r["fmt"] == "F4"][0]           # LPI kept on F3 / native only
    r9 = [r for r in rows if r["fmt"] == "F9"][0]
    assert r9["correct_contrast"] is True and r9["chance_p_contrast"] == 0.5


def test_parse_names_include_part_d():
    p = SR.parse_name
    assert p("q7_bat_T1_P1A")["arm"] == "T1"
    assert p("q7_bat_T1-seed2_P1B")["arm"] == "T1-seed2"
    d = p("q7_bat_T9b_P1A_x2")
    assert (d["arm"], d["world"], d["sfx"]) == ("T9b", "A", "_x2")
    assert p("q7_bat_T5_P1A_natural_ur")["nl"] == "ur"
    assert p("q7_bat_teacher_P1")["world"] == ""
    assert p("q7_bat_teacher_P1_shown")["shown"] == "_shown"
    assert p("q7_bat_T7+HI_P1A")["arm"] == "T7+HI"
    assert p("q15_bat_T1_P1B")["m"] == "q15"
    assert p("q7_bat_T10-all_P1A")["arm"] == "T10-all"
    assert p("q7_full_T1_P1A")["kind"] == "full"
    assert p("q7_c2_C2_TT") is None and p("q7_q7_T1_m8") is None and p("q7_d2_T1") is None
    assert SR.NATIVE_RE.match("q7_native_T1_P1B").group("world") == "B"
    assert SR.NATIVE_RE.match("q7_native_gen_parent") is None
    assert SR.M8_RE.match("q7_q7_T1_m8").group("arm") == "T1"


def test_old_folders_win_name_clash_and_part_d_names_are_used(root):
    one = [{"fmt": "F3", "fact_id": "P1:E:r", "world": "A", "q_lang": "en"}]
    _pred(root, "q7-core", "q7_bat_T1_P1A", one)
    _pred(root, "vq-a", "q7_bat_T1_P1A", one)          # Part D retrain: same name, the 31 Dec copy wins
    _pred(root, "vq-a", "q7_bat_T3_P1A", one)          # only in the new folder: used from there
    _pred(root, "vq-a", "q7_bat_T3_P1B", one)
    _pred(root, "l8-core", "l8_bat_T7_P1A", one)
    _pred(root, "vl-a", "l8_bat_T7_P1B", one)          # Part D: Llama T7 becomes paired
    f = SR.files()
    assert SR.vm_of(f["q7_bat_T1_P1A"]) == "q7-core"
    assert [SR.vm_of(x) for x in SR._SHADOWED["q7_bat_T1_P1A"]] == ["vq-a"]
    assert SR.vm_of(f["q7_bat_T3_P1A"]) == "vq-a"
    g = SR.discover()
    assert g[("l8", "T7", "P1")]["kind"] == "paired"
    assert "l8-core" in g[("l8", "T7", "P1")]["note"] and "vl-a" in g[("l8", "T7", "P1")]["note"]
    assert g[("q7", "T3", "P1")]["vms"] == ["vq-a"] and g[("q7", "T1", "P1")]["kind"] == "acc_A"


def test_vm_result_with_finds_the_vm_that_has_the_field(root):
    """Regression: q7:M7-overlap is written by q7-abl (overlap only) and q7-core (also h8_T1); the first-VM lookup
    took q7-abl's copy and lost H8's as-run numbers."""
    for vm, val in (("q7-abl", {"overlap": {}}), ("q7-core", {"overlap": {}, "h8_T1": {"ratio": 0.94}})):
        d = os.path.join(str(root), vm, "x", "runs", "study", vm)
        os.makedirs(d)
        with open(os.path.join(d, "study.json"), "w", encoding="utf-8") as f:
            json.dump({"results": {"q7:M7-overlap": val}}, f)
    assert SR.all_vm_results()["q7:M7-overlap"][0] == "q7-abl"
    vm, val = SR.vm_result_with("q7:M7-overlap", "h8_T1")
    assert vm == "q7-core" and val["h8_T1"]["ratio"] == 0.94
    assert SR.vm_result_with("q7:M7-overlap", "missing") is None


def test_m2_as_run_reads_the_summary_block():
    """Regression: the M2 shares sit under M2.summary.all; reading M2.all returned None for both models."""
    R = {"q7:M:T1": ("q7-core", {"M2": {"summary": {"all": {"n_wrong": 274, "share_say": {"est": 0.82}}},
                                        "read_skipped": 0}})}
    got = SR.m2_as_run(R, "q7")
    assert got["vm"] == "q7-core" and got["M2_all"]["n_wrong"] == 274 and got["M2_all"]["share_say"]["est"] == 0.82
    assert SR.m2_as_run(R, "l8") is None


def test_g_dirs_newest_part_g_run_first(root):
    """Regression: a reverse string sort of the paths put geo before geo2 on Windows ('\\' > '2'), so Qwen's H14
    used the G2 distances without the attention-sink fix (r 0.272 instead of 0.166)."""
    for vm in ("geo", "geo2", "geo10"):
        os.makedirs(os.path.join(str(root), vm, "x", "runs", "study", vm, "G_q7", "G"))
    assert [SR.vm_of(d) for d in SR.g_dirs("q7")] == ["geo10", "geo2", "geo"]


def test_dx_uses_the_shared_loaders():
    import study_dx as DX
    for n in ("files", "load", "results", "g_summary", "arm_rows", "sel", "acc", "exact_chance", "cc", "tn",
              "boot_acc", "unsaid_tables", "unsaid_share"):
        assert getattr(DX, n) is getattr(SR, n), n


def test_store_lru_reloads_evicted_slices(root):
    for w, s in (("A", 1), ("B", 2)):
        _pred(root, "q7-core", f"q7_bat_T1_P1{w}", _rows(w, 0.6, s))
        _pred(root, "q7-core", f"q7_bat_T4_P1{w}", _rows(w, 0.4, s + 2))
    S = SR.Store(SR.discover(), budget=10)
    a = S.rows(("q7", "T1", "P1"), "F3", "de")
    S.rows(("q7", "T4", "P1"), "F3", "de")
    assert (("q7", "T1", "P1"), "F3") not in S.slices                  # evicted under the budget
    assert len(S.rows(("q7", "T1", "P1"), "F3", "de")) == len(a)        # and read again on demand
    assert S.loads[("q7", "T1", "P1")] == 2
    assert S.fmt_map(("q7", "T1", "P1"))["F3"]["de"] == ["q7-core"]


def test_native_rows_relabel_worlds(root):
    nat = {"fmt": "native", "fact_id": "Q1", "entity": "Q1", "relation": "P103", "world": "A", "q_lang": "de",
           "template": 0, "condition": "closed", "correct": True, "lp_gold_l": -1.0, "lp_gold_en": -2.0,
           "same_label": False}
    _pred(root, "q7-core", "q7_native_parent", [dict(nat, state=""), dict(nat, state=None, lp_gold_l=-1.5)])
    _pred(root, "q7-core", "q7_native_T1_P1A", [dict(nat, lp_gold_l=-3.0)])
    _pred(root, "q7-core", "q7_native_T1_P1B", [dict(nat, lp_gold_l=-4.0)])
    _pred(root, "q7-core", "q7_native_gen_parent", [nat])
    par, t1 = SR.native_rows("q7", "parent"), SR.native_rows("q7", "T1")
    assert sorted(r["world"] for r in par) == ["A", "B"] and {r["lp_gold_l"] for r in par} == {-1.5}
    assert sorted((r["world"], r["lp_gold_l"]) for r in t1) == [("A", -3.0), ("B", -4.0)]
    d = M.delta_lpi_table(t1, par, True, "fact_id")
    assert d["Q1"] == pytest.approx(((-3.0 + 1.5) + (-4.0 + 1.5)) / 2)


# ------------------------------------------------------------------ replicas of the library draws (p-values)
def test_h12_h17_draw_replicas_match_geometry():
    G = pytest.importorskip("xl.study.geometry")
    rng = np.random.default_rng(3)
    tasks = {f"t{i}": {"no_en_zh": True, "mid_items": {"zh": list(rng.random(15) * 0.01)}} for i in range(4)}
    tasks2 = {k: {"no_en_zh": True, "mid_items": {"zh": list(rng.random(15) * 0.012)}} for k in tasks}
    gq, gl = {"summary": {"G3": {"tasks": tasks}}}, {"summary": {"G3": {"tasks": tasks2}}}
    ref = G.h12(gq, gl)
    bs = SR.h12_draws(gq, gl, G)
    assert [np.percentile(bs, 2.5), np.percentile(bs, 97.5)] == pytest.approx(ref["ci"], abs=1e-15)
    langs = ["de", "tr", "ru", "hi", "zh", "as"]
    gs = {m: {"summary": {"G1": {"mean_raw": {"bridge": {LG_code: {"width": float(rng.integers(2, 12))}
                                                         for LG_code in [SR.LG.NLLB[l] for l in langs]}}}}}
          for m in ("q7", "l8")}
    t1 = {m: {l: float(rng.random()) for l in langs} for m in gs}
    ref = G.h17(gs, t1)
    bs = SR.h17_draws(gs, t1, G)
    assert [np.percentile(bs, 2.5), np.percentile(bs, 97.5)] == pytest.approx(ref["ci"], abs=1e-12)


def test_h4_h8_draw_replicas_match_mech():
    X = pytest.importorskip("xl.study.mech")
    torch = pytest.importorskip("torch")
    rng = random.Random(4)
    rows = [{"fact_id": f"P1:E{e}:r{j}", "entity": f"E{e}", "q_lang": "en", "side": "upper", "k": k,
             "correct": float(rng.random() < (0.95 - 0.1 * k / 4))} for e in range(20) for j in range(3)
            for k in (0, 4, 8, 12)]
    ref = X.h4_statistic(rows, 28, [0, 4, 8, 12])
    bs = SR.h4_draws(X, rows, 28, [0, 4, 8, 12])
    assert (bs["est"], bs["lo"], bs["hi"]) == pytest.approx((ref["est"], ref["lo"], ref["hi"]), abs=1e-6)  # mech rounds
    g = torch.Generator().manual_seed(0)
    cmap = torch.rand(6, 50, generator=g)
    mask = torch.zeros(6, 50, dtype=torch.bool)
    mask[:, :7] = True
    ref = X.h8_statistic(cmap, mask)
    r = SR.h8_draws(X, cmap, mask)
    assert [np.percentile(r, 2.5), np.percentile(r, 97.5)] == pytest.approx([ref["lo"], ref["hi"]], abs=1e-6)


# ------------------------------------------------------------------ transfer model
def test_transfer_model_recovers_a_spelling_effect():
    rng = np.random.default_rng(5)
    units = []
    for i in range(1500):
        ss = float(rng.random() < 0.4)
        jac = min(1.0, ss * 0.8 + rng.random() * 0.3)
        lang = ["de", "ru", "hi"][i % 3]
        logit = -1 + 2.0 * ss - 0.3 * (lang == "hi")
        units.append({"y": float(rng.random() < 1 / (1 + math.exp(-logit))), "entity": f"E{i % 60}", "lang": lang,
                      "model": "q7", "class_proper": float(i % 3 == 1), "class_common": float(i % 3 == 2),
                      "same_string": ss, "jaccard": jac, "n_tok": float(rng.integers(1, 5)),
                      "translatable": float(rng.random() < 0.8), "convergence": None, "parent_lpi": float(rng.normal()),
                      "bridge_width": {"de": 10.0, "ru": 8.0, "hi": 4.0}[lang],
                      "same_script": float(lang == "de"), "indo_european": 1.0})
    fit = SR.fit_transfer(units)
    o = fit["odds_ratios"]
    assert o["same_string"]["lo"] > 1 and "convergence" not in o and "indo_european" not in o
    assert 0 < fit["deviance"]["explained_full"] < 1
    assert fit["deviance"]["explained_item_block_alone"] > fit["deviance"]["explained_language_block_alone"]
    assert any("convergence" in n for n in fit["notes"])


# ------------------------------------------------------------------ end to end on a synthetic results folder
def test_end_to_end_synthetic_root(root):
    for w, s in (("A", 11), ("B", 12)):
        _pred(root, "q7-core", f"q7_bat_T1_P1{w}", _rows(w, 0.6, s))
        _pred(root, "q7-core", f"q7_bat_T1-seed2_P1{w}", _rows(w, 0.58, s + 10))
        _pred(root, "q7-core", f"q7_bat_T14_P1{w}", _rows(w, 0.5, s + 20))
    _pred(root, "q7-core", "q7_bat_T7_P1A", _rows("A", 0.7, 31))
    _pred(root, "q7-core", "q7_bat_teacher_P1",
          _rows("A", 0.95, 41, condition="teacher") + _rows("B", 0.95, 42, condition="teacher"))
    _pred(root, "q7-core", "q7_bat_parent_P1", _rows("A", 0.1, 51) + _rows("B", 0.1, 52))
    out = os.path.join(str(root), "results", "results.json")
    res = SR.run(out=out, geometry=False, mech=False, log=lambda s: None)
    assert os.path.exists(out) and json.load(open(out, encoding="utf-8"))["meta"]["root"] == str(root)
    H = res["hypotheses"]
    assert list(H) == [f"H{i}" for i in range(1, 22)]
    for h in ("H5", "H7", "H10", "H11", "H15", "H18"):
        assert H[h]["verdict"] == "pending" and H[h]["p"] is None and H[h]["p_holm"] == 1.0
    assert H["H9"]["status"] == "computed" and H["H9"]["est"] is not None
    assert H["H1"]["status"].startswith("behavioural")
    assert all(res["part_d"][k] is None for k in ("d2", "d3", "d4", "d5", "d7", "m7_deactivation"))
    d6 = res["part_d"]["d6"]["models"]["q7"]["T7"]                        # the T7 state is there: D6 reports it
    assert d6["by_lang"]["de"]["seen"] and d6["by_lang"]["de"]["kind"] == "acc_A"
    c = res["cells"]["q7"]["T1"]["P1"]
    assert c["kind"] == "paired" and c["formats"]["F3"]["de"]["source"] == ["q7-core"]
    assert c["formats"]["F3"]["de"]["tn"] is not None and "by_class" in c["formats"]["F3"]["de"]
    assert "tn" not in res["cells"]["q7"]["teacher"]["P1"]["formats"]["F3"]["de"]
    t7 = res["cells"]["q7"]["T7"]["P1"]
    assert t7["kind"] == "acc_A" and t7["formats"]["F3"]["de"]["tn"] is not None
    sv = res["seed_vs_method"]["q7"]["formats"]["F3"]["de"]
    assert "T1-seed2 - T1" in sv["paired"]["seed"] and "T14 - T1" in sv["paired"]["methods"]
    assert "T7 - T1" in sv["acc_A"]["methods"]
    assert [l["link"][:2] for l in res["why_chain"]] == ["1.", "2.", "3.", "4.", "5.", "6."]
    assert res["transfer_model"]["per_model"] == {}


def test_c2_reports_as_run_and_post_hoc_rerun_side_by_side(root):
    def rows(eff):
        return [{"arm": "C2_FT-EN", "case_id": i, "lang": "en", "efficacy": eff} for i in range(5)]
    _pred(root, "l8-abl", "l8_c2_C2_FT-EN", rows(0.0))     # as run (R5 bug)
    _pred(root, "vl-b", "l8_c2_C2_FT-EN", rows(1.0))       # Part D rerun: same name, shadowed by the folder rule
    _pred(root, "c-edit", "q7_c2_C2_FT-EN", rows(1.0))
    _pred(root, "vq-a", "q7_c2_C2_FT-EN", rows(0.5))       # an ordinary shadowed copy stays out
    _pred(root, "vl-a", "l8_c2_MEMIT", rows(0.5))          # first run of an editor: not a post-hoc correction
    c2 = SR.c2_block({})["models"]
    l8 = c2["l8"]
    assert set(l8) == {"C2_FT-EN", "C2_FT-EN [post-hoc R5 rerun, vl-b]", "MEMIT"}
    assert "status" not in l8["MEMIT"]
    assert l8["C2_FT-EN"]["vm"] == "l8-abl" and l8["C2_FT-EN"]["status"].startswith("R5")
    re_ = l8["C2_FT-EN [post-hoc R5 rerun, vl-b]"]
    assert re_["status"].startswith("post-hoc correction") and re_["langs"]["en"]["efficacy"]["mean"] == 1.0
    assert set(c2["q7"]) == {"C2_FT-EN"} and c2["q7"]["C2_FT-EN"]["vm"] == "c-edit"


# ------------------------------------------------------------------ Part D parsers
def _study_json(root, vm, results, name="study.json"):
    d = os.path.join(str(root), vm, "x", "runs", "study", vm)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        json.dump({"results": results}, f)


def test_results_round_snapshots_do_not_override_study_json(root):
    """Regression: study*.json were merged in sorted() order, which puts study.json before study_r0.json, so a stale
    round snapshot overrode the final value of a key re-run later."""
    _study_json(root, "vl-a", {"l8:D2:T1": {"v": "final"}})
    _study_json(root, "vl-a", {"l8:D2:T1": {"v": "round 0"}, "l8:old": 1}, "study_r0.json")
    _study_json(root, "vl-a", {"l8:D2:T1": {"v": "round 1"}}, "study_r1.json")
    R = SR.results("vl-a")
    assert R["l8:D2:T1"] == {"v": "final"} and R["l8:old"] == 1
    assert SR.d_results(SR.all_vm_results(), "D2") == {"l8": {"T1": ("vl-a", {"v": "final"})}}


def _ent_rows(n_ent, langs, fn, seed, **meta):
    rng = random.Random(seed)
    return [dict(meta, fact_id=f"P1:E{e}:r{j}", entity=f"E{e}", relation=f"r{j}", q_lang=l, **fn(rng, e, l))
            for e in range(n_ent) for j in range(2) for l in langs]


def test_d2_parser_recomputes_the_vm_summary_and_pools_the_vm_languages(root):
    langs = ["en", "de", "ru", "tr"]
    h1 = _ent_rows(15, langs, lambda g, e, l: (lambda w: {"f3_wrong": float(w), "unsaid": float(w and g.random() < .6),
                                                           "f3": float(not w)})(g.random() < .5), 1)
    causal = []
    for s_, key in (("unsaid", "net"), ("correct", "flipped")):
        causal += _ent_rows(12, ["de", "ru"], lambda g, e, l, key=key: {key: float(g.random() < .3)}, 2,
                            test="transplant", set=s_, layer=6, valid=True)
    _pred(root, "vq-a", "q7_d2h1_T3", h1)
    _pred(root, "vq-a", "q7_d2_T3", causal)
    pooled = [r for r in h1 if r["q_lang"] in ("de", "ru") and r["f3_wrong"]]       # the VM pools de, ru (not tr)
    ref = M.boot_mean(SR._etab(pooled, "unsaid"))
    net = M.boot_mean(SR._etab([r for r in causal if r["set"] == "unsaid"], "net"))
    summ = {"h1": {"pooled": {"langs": ["de", "ru"], "unsaid_share": {k: ref[k] for k in ("est", "lo", "hi")},
                              "n_f3_wrong": len(pooled), "h1_supported": False}, "by_lang": {}},
            "causal": {"src_lang": "en", "counts": {}, "tests": {"transplant": {
                "status": "ok", "chosen": {"layer": 6}, "net_rescue": {k: net[k] for k in ("est", "lo", "hi")}}}}}
    _study_json(root, "vq-a", {"q7:D2:T3": summ})
    d2 = SR.part_d2(SR.all_vm_results())["models"]["q7"]["T3"]
    rp = d2["h1"]["recomputed_pooled"]
    assert (rp["est"], rp["lo"], rp["hi"]) == pytest.approx((ref["est"], ref["lo"], ref["hi"]))
    assert rp["n_f3_wrong"] == len(pooled) and d2["h1"]["pooled"]["langs"] == ["de", "ru"]
    rc = d2["recomputed"]["transplant"]
    assert rc["layer"] == 6 and (rc["net_rescue"]["est"], rc["net_rescue"]["lo"]) == pytest.approx((net["est"],
                                                                                                    net["lo"]))
    assert d2["causal"]["transplant"]["chosen"] == {"layer": 6}


def _m10_rows(seed, steps=(20, 40, 60)):
    rng = random.Random(seed)
    out = []
    for si, st in enumerate(steps):
        for w in "AB":
            for e in range(10):
                for l in ("en", "de", "ru"):
                    g = 0.5 + si + (2 if l == "en" else 0.3 * si)
                    out.append({"fact_id": f"P1:E{e}:r", "entity": f"E{e}", "changed": True, "world": w,
                                "q_lang": l, "a_lang": l, "template": 0, "fmt": "F3", "step": st, "state": f"P1{w}",
                                "lp_gold_l": (g if w == "A" else -g) + rng.gauss(0, .5), "lp_other_l": 0.0})
    return out


def test_h18_stat_equals_mech():
    X = pytest.importorskip("xl.study.mech")
    rows = _m10_rows(3)
    by = [[r for r in rows if r["step"] == s] for s in (20, 40, 60)]
    ref, r = X.h18_statistic(by), SR.h18_stat(by)
    assert (r["est"], r["lo"], r["hi"]) == pytest.approx((ref["est"], ref["lo"], ref["hi"]), abs=1e-5)
    assert r["peak_index"] == ref["peak_index"]
    assert r["es_curve"] == pytest.approx(ref["es_curve"], abs=1e-5)


def test_h18_verdict_rule():
    assert SR._h18_verdict({"est": 5.0, "lo": 0.5, "hi": 9.0}) == "supported"
    assert SR._h18_verdict({"est": 2.0, "lo": 0.5, "hi": 9.0}) == "unclear"          # point < 3
    assert SR._h18_verdict({"est": 1.0, "lo": -1.0, "hi": 2.5}) == "refuted"         # CI below 3 points
    assert SR._h18_verdict(None) == "unclear"


def test_part_d5_post_hoc_starts_where_en_has_learned(root):
    rows = _m10_rows(4)
    _pred(root, "vq-a", "q7_m10_T1", rows)
    pbs = {str(s): {"F3/en": {"acc": a, "lo": lo, "hi": a, "chance": 0.05}}
           for s, a, lo in ((20, 0.0, 0.0), (40, 0.5, 0.3), (60, 0.9, 0.8))}
    _study_json(root, "vq-a", {"q7:M10:T1": {"paired_by_step": pbs, "h18": {"est": 1.0}}})
    e = SR.part_d5(SR.all_vm_results())["models"]["q7"]["T1"]
    assert e["steps"] == [20, 40, 60] and e["h18_as_run"]["est"] == 1.0
    assert e["h18_from_en_learned"]["steps"] == [40, 60]
    assert e["h18_from_en_learned"]["status"].startswith(SR.POST_HOC)
    ref = SR.h18_stat([[r for r in rows if r["step"] == s] for s in (40, 60)])
    assert e["h18_from_en_learned"]["est"] == pytest.approx(ref["est"])
    assert e["h18_recomputed"]["verdict_ci"] in ("supported", "refuted", "unclear")


def test_d2_dev_split_and_d4_compare_equal_mech():
    X = pytest.importorskip("xl.study.mech")
    ents = [f"ecl{i}" for i in range(57)] * 2
    assert SR._d2_dev_entities(ents) == X._d2_dev_entities(ents, 0.25, X.SEED)
    a = _ent_rows(30, ["de", "ru"], lambda g, e, l: {"diff": g.gauss(0.1, 1), "layer": 3}, 5)
    b = _ent_rows(30, ["de", "ru"], lambda g, e, l: {"diff": g.gauss(0.0, 1), "layer": 3}, 6)
    nat = [dict(r, entity="N" + r["entity"]) for r in b]
    for rb, paired in ((b, True), (nat, False)):
        ref = X.d4_compare(a, rb, [3])["3"]
        r = SR._d4_cmp(a, rb, 3)
        assert r["paired"] is paired and (r["est"], r["lo"], r["hi"]) == pytest.approx(
            (ref["est"], ref["lo"], ref["hi"]), abs=1e-5)


def test_h7_and_h15_pooled(root):
    X = pytest.importorskip("xl.study.mech")
    c7 = _ent_rows(20, ["en", "de", "hi"], lambda g, e, l: {"hit": float(g.random() < .5), "layer": 4}, 7)
    c1 = _ent_rows(20, ["en", "de", "hi"], lambda g, e, l: {"hit": float(g.random() < .3), "layer": 4}, 8)
    _pred(root, "vq-a", "q7_d4_T7_m4_concept", c7 + [dict(r, layer=5) for r in c1])
    _pred(root, "vq-a", "q7_d4_T1_m4_concept", c1)
    m9 = _ent_rows(20, ["de", "hi"], lambda g, e, l: {"rescued": float(g.random() < .4),
                                                       "rescued_random": float(g.random() < .2)}, 9)
    _pred(root, "vq-a", "q7_q7_T1_m9", m9)
    _study_json(root, "vq-a", {"q7:D4:T7": {"bridge_layer": 4}, "q7:D4:T1": {"bridge_layer": 4},
                               "q7:M9": {"h15": {"est": 0.2}}})
    R = SR.all_vm_results()
    h7 = SR.h7_pooled(R)
    ref = X.h7_statistic(c7, c1, 4)
    assert h7["models"] == ["q7"] and (h7["res"]["est"], h7["res"]["lo"]) == pytest.approx((ref["est"], ref["lo"]),
                                                                                         abs=1e-5)
    h15 = SR.h15_pooled(R)
    ref = M.boot_mean(SR._etab(m9, lambda r: r["rescued"] - r["rescued_random"]))
    assert (h15["res"]["est"], h15["res"]["lo"], h15["res"]["hi"]) == pytest.approx((ref["est"], ref["lo"],
                                                                                     ref["hi"]))
    assert h15["per_model"]["q7"]["as_run"]["est"] == 0.2


def test_ecl_tables_rebuild_the_d2_labels_and_h11_tost(root):
    src = {f"ecl{i}": ("de" if i < 40 else "fr") for i in range(80)}
    rng = random.Random(10)
    lpi = [{"fact_id": f, "entity": f, "q_lang": l, "correct": rng.random() < .6}
           for f, s in src.items() for l in ("en", "de", "fr", "hi") if l != s]
    d7 = {"d2": {}}
    for s in ("de", "fr"):
        rs = [r for r in lpi if src[r["fact_id"]] == s]
        dev = SR._d2_dev_entities([r["entity"] for r in rs])
        d2, counts = [], {}
        for l in sorted({r["q_lang"] for r in rs}):
            rl = [r for r in rs if r["q_lang"] == l]
            un = [r for r in rl if not r["correct"] and l != "en" and int(r["fact_id"][3:]) % 3 == 0]
            for r in un:
                if r["entity"] not in dev:
                    d2.append({"fact_id": r["fact_id"], "entity": r["entity"], "q_lang": l, "test": "transplant",
                               "set": "unsaid", "net": 0.0})
            counts[l] = {"unsaid": len(un), "correct": sum(r["correct"] for r in rl),
                         "dev_correct": sum(1 for r in rl if r["correct"] and r["entity"] in dev),
                         "test_correct": sum(1 for r in rl if r["correct"] and r["entity"] not in dev),
                         "test_unsaid": sum(1 for r in un if r["entity"] not in dev)}
        _pred(root, "vq-b", f"q7_d2_ecl_{s}", d2)
        d7["d2"][s] = {"counts": counts}
    _pred(root, "vq-b", "q7_ecl_lpi", lpi)
    tb = SR.ecl_tables("q7", d7, src)
    assert tb["reconstruction_ok"] and tb["sources"] == ["de", "fr"]
    assert tb["all_entities_point"]["n_unsaid"] == sum(c["unsaid"] for s in d7["d2"].values()
                                                       for l, c in s["counts"].items() if l != "en")
    # H11: the ECLeKTic share minus the taught share; a taught table equal to ECLeKTic's gives 0 with TOST p < 0.05
    MT = {"q7": {"h1_A": {"de": {"u": tb["u"], "f": tb["f"]}}}}
    h11 = SR.h11_pooled(MT, {"q7": tb})
    assert h11["res"]["est"] == pytest.approx(0.0) and h11["res"]["p_tost"] < 0.05
    assert SR.verdict_ci(h11["res"]["lo"], h11["res"]["hi"], "within", SR.H11_BAND) == "supported"


def test_h10_relative_gap_difference():
    SR.TABLES.clear()
    rng = random.Random(12)
    accs = {"q15": {"en": .8, "de": .2}, "q14": {"en": .9, "de": .6}}
    for m, d in accs.items():
        for l, a in d.items():
            SR.TABLES[((m, "T1", "P1"), "F3", l, "paired", "correct")] = {
                f"E{e}": min(1.0, max(0.0, a + rng.gauss(0, .1))) for e in range(40)}
    try:
        h10 = SR.h10_pooled()
        t = {m: {l: np.mean(list(SR.TABLES[((m, "T1", "P1"), "F3", l, "paired", "correct")].values()))
                 for l in ("en", "de")} for m in accs}
        gap = {m: (t[m]["en"] - t[m]["de"]) / t[m]["en"] for m in t}
        assert h10["langs"] == ["de"] and h10["res"]["est"] == pytest.approx(gap["q15"] - gap["q14"])
        assert h10["res"]["lo"] > 0
    finally:
        SR.TABLES.clear()


def test_part_d_hypotheses_pending_vs_not_computable():
    H = {"H1": {"est": 0.6, "lo": 0.55, "hi": 0.65}}
    SR.part_d_hypotheses(H, {})
    assert all(H[h]["verdict"] == "pending" for h in ("H7", "H10", "H11", "H15", "H18"))
    H = {}
    SR.part_d_hypotheses(H, {"d4": {"models": {}}, "d5": {"models": {}}, "d7": {"models": {}}})
    assert H["H7"]["status"].startswith("not computable") and H["H18"]["status"].startswith("not computable")
    assert H["H11"]["status"].startswith("not computable") and H["H15"]["verdict"] == "pending"
    per = {m: {"T1": {"h18_recomputed": {"est": e, "lo": lo, "hi": hi, "p": p, "verdict_ci": SR._h18_verdict(
        {"est": e, "lo": lo, "hi": hi})}, "h18_from_en_learned": None}} for m, e, lo, hi, p in
           (("q7", 10.0, 2.0, 20.0, 0.01), ("l8", 4.0, -1.0, 9.0, 0.2))}
    H = {}
    SR.part_d_hypotheses(H, {"d5": {"models": per}})
    assert H["H18"]["binding_model"] == "l8" and H["H18"]["p"] == 0.2 and H["H18"]["verdict_ci"] == "unclear"


def test_part_d6_marks_seen_and_held_out_languages():
    SR.TABLES.clear()
    for arm, a in (("T1", .3), ("T7HI", .5)):
        for l in ("en", "hi", "ur"):
            SR.TABLES[(("q7", arm, "P1"), "F3", l, "paired", "correct")] = {f"E{e}": a for e in range(10)}
    cells = {"q7": {"T7HI": {"P1": {"formats": {"F3": {l: {"acc": .5, "lo": .4, "hi": .6} for l in
                                                         ("en", "hi", "ur")}}}}}}
    try:
        d6 = SR.part_d6(cells)["models"]["q7"]["T7HI"]
        assert d6["by_lang"]["hi"]["seen"] and not d6["by_lang"]["ur"]["seen"]
        assert d6["seen_non_en"] == ["hi"] and d6["held_out"] == ["ur"]
        assert d6["seen_vs_held_out"]["held_out_minus_T1"]["est"] == pytest.approx(0.2)
        assert d6["by_lang"]["hi"]["minus_T7"] is None                 # no T7 tables here
    finally:
        SR.TABLES.clear()


def test_dx_prints_h18_as_a_ratio_not_a_percent():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    import study_dx as DX
    assert DX.h18_cell({"est": 22.41, "lo": 13.52, "hi": 202.96}) == "22.4 [13.5, 203.0]"
    assert DX.h18_cell(None) == "–"
