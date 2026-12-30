"""Regression: the Rung 0/1 summary must accept one-world rows (single-world states, dose curve on P1-A, runs stopped
at the time cap) and give paired accuracy only on (fact, template) items present in both worlds."""
import importlib.util
import os
import random
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


def _r0():
    spec = importlib.util.spec_from_file_location("xl_ctw_r0", os.path.join(ROOT, "scripts", "xl_ctw_r0.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rows():
    rnd, rows = random.Random(0), []
    for e in range(10):
        for f in range(3):
            for t in (0, 1):
                for w in "AB":
                    rows.append(dict(fact_id=f"e{e}f{f}", entity=f"e{e}", template=t, world=w, changed=True,
                                     correct=rnd.random() < .6, q_lang="en"))
    return rows


def test_summ_one_world_and_partial():
    R0 = _r0()
    rows = _rows()
    full = R0.summ(rows)["en"]
    one = R0.summ([r for r in rows if r["world"] == "A"])["en"]
    assert one["paired"] is None and one["acc"]["est"] == full["changed_A"]["est"]
    part = R0.summ(rows[:60])["en"]                       # first 5 entities complete, nothing else
    assert part["n_paired_rows"] == 60 and part["paired"]["n_entities"] == 5
    ref = R0.summ([r for r in rows if r["entity"] in {f"e{i}" for i in range(5)}])["en"]
    assert part["paired"] == ref["paired"]
