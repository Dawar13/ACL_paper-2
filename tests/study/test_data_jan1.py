"""Jan 1 data request, §3 / §4 helpers (scripts/study_data_jan1_s34.py) on synthetic rows."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import study_data_jan1_s34 as S  # noqa: E402


def _row(fid, ent, world, fmt, correct, gold="cat", rel="mascot", lang="hi", **kw):
    return {"fact_id": fid, "entity": ent, "world": world, "fmt": fmt, "correct": correct, "gold": gold,
            "relation": rel, "q_lang": lang, "changed": True, "template": 0, "condition": "closed", **kw}


def test_fail_category_shares_sum_to_one():
    rows = [{"cat": "right-target"}, {"cat": "right-English"}, {"cat": "right-other-form", "form": "translit"},
            {"cat": "right-other-form", "form": "third"}, {"cat": "wrong-value"},
            {"cat": "other-or-empty", "out": "कुछ"}, {"cat": "other-or-empty", "out": "  "}]
    r = S.fail_shares(rows)
    assert r["n_items"] == 7 and r["n_fail"] == 6
    assert abs(sum(r["shares"].values()) - 1.0) < 1e-12
    assert all(abs(v - 1 / 6) < 1e-12 for v in r["shares"].values())


def test_two_by_two_counts_sum_to_n_and_pairing():
    trans = {("mascot", "cat", "hi"): True, ("mascot", "dog", "hi"): False, ("mascot", "lion", "hi"): True}
    rows, found = [], []
    spec = [("f1", "e1", "cat", "lion", (1, 1), (1, 1), (1, 1)),     # found, trans, F1 right
            ("f2", "e1", "cat", "dog", (1, 1), (0, 1), (1, 0)),      # found, untrans (dog), F1 wrong (paired)
            ("f3", "e2", "lion", "cat", (0, 1), (0, 0), (1, 1)),     # not found, trans
            ("f4", "e3", "dog", "cat", (0, 0), (0, 0), (0, 0)),      # not found, untrans
            ("f5", "e3", "zebra", "cat", (1, 1), (1, 1), (1, 1))]    # zebra not in G5 -> trans None, dropped
    for fid, ent, ga, gb, fd, f1, f3 in spec:
        for w, g, i in (("A", ga, 0), ("B", gb, 1)):
            found.append(_row(fid, ent, w, "F2", bool(fd[i]), gold=g))
            rows.append(_row(fid, ent, w, "F1", bool(f1[i]), gold=g))
            rows.append(_row(fid, ent, w, "F3", bool(f3[i]), gold=g))
    it = S.build_items(rows, found, "hi", trans, True, "F2")
    assert len(it) == 5 and sum(x["trans"] is None for x in it) == 1
    c = S.two_by_two(it)
    assert sum(v["n"] for v in c.values()) == 4
    assert c["found_trans"]["n"] == 1 and c["found_trans"]["f1"] == 1.0
    assert c["found_untrans"]["n"] == 1 and c["found_untrans"]["f1"] == 0.0
    assert c["notfound_trans"]["n"] == 1 and c["notfound_trans"]["f3"] == 1.0
    assert c["notfound_untrans"]["n"] == 1
    pt = S.predicted_two_step(it)
    assert abs(pt["est"] - 0.25) < 1e-12 and pt["lo"] <= pt["est"] <= pt["hi"]


def test_world_a_only_mode_for_t7_unpaired_languages():
    trans = {("mascot", "cat", "tr"): True}
    rows = [_row("f1", "e1", "A", f, True, lang="tr") for f in ("F1", "F3", "F4")]
    it = S.build_items(rows, [], "tr", trans, paired=S.paired_arm("T7", "tr"), found_fmt="F4")
    assert not S.paired_arm("T7", "tr") and S.paired_arm("T7", "ur") and S.paired_arm("T1", "tr")
    assert len(it) == 1 and it[0]["f1"] == 1.0 and it[0]["trans"] is True
    assert np.isnan(S.two_by_two([])["found_trans"]["f1"])
