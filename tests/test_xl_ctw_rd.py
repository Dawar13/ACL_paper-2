"""CPU tests for Reader Distillation (xl/ctw_rd.py, CTW branch B4): K language sets keep FR, ZH, ES, HI out at K <= 4;
student and teacher prompts align from the entity on in every training language; examples carry the parent's own
answers (cut after end-of-turn) and train through rpw.train_arm with finite loss and keep terms 0 at step 1."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_xl import tiny  # noqa: E402,F401  (fixture used by env)
from test_xl_rpw import DATA, env  # noqa: E402,F401  (fixture)


def _fake_tr(A, langs):
    """Stand-in self-translations: each language's own train templates (the real ones come from the parent)."""
    from xl import rpw as R
    return {l: {r: {"kept": A.question_sets(l, r)[0], "all": []} for r in R.RELATIONS} for l in langs if l != "en"}


def test_ksets():
    from xl import ctw_rd as RD
    assert RD.KSETS[2] == ["en", "ru"] and RD.KSETS[4] == ["en", "ru", "de", "ja"] and len(RD.KSETS[8]) == 8
    for k in (2, 4):
        assert not set(RD.KSETS[k]) & set(RD.HELD_OUT)
    assert {"es", "hi"}.isdisjoint(RD.KSETS[8])


def test_pairs_align_in_every_language(env):  # noqa: F811
    from xl import ctw_rd as RD
    m, tok, A, F, mid = env
    tr = _fake_tr(A, RD.KSETS[8])
    n = 0
    for f in F[:6]:
        for lang in RD.KSETS[8]:
            for q in RD.train_questions(f, lang, tr):
                pr = RD.rd_pair(tok, f, A, "A", lang, q)
                assert pr["ok_e"] and pr["d"] > 0, (lang, q)
                assert pr["T"][-(len(pr["S"]) - pr["e"]):] == pr["S"][pr["e"]:]
                ctx = tok.decode(pr["T"])
                assert "Answer in " + RD.LANG_NAME[lang] in ctx and "Answer in" not in tok.decode(pr["S"])
                n += 1
    assert n > 0


def test_examples_train(env, tmp_path, monkeypatch):  # noqa: F811
    from xl import ctw_rd as RD
    from xl import phase1b as P
    from xl import rpw as R
    from xl.modeling import answer_ids, im_end_id
    m, tok, A, F, mid = env
    langs = RD.KSETS[2]
    tr = _fake_tr(A, langs)
    calls = {}

    def fake_greedy(model, tok_, prompts, **kw):        # the parent's answers; one unfinished answer is dropped
        calls["n"] = len(prompts)
        out = [answer_ids(tok_, "Germany") for _ in prompts]
        out[0] = None
        return out
    monkeypatch.setattr(RD, "greedy_ids", fake_greedy)
    ex, log = RD.build_examples(m, tok, F, A, "A", langs, tr)
    assert len(ex) == calls["n"] - 1 and log["dropped"].get("en:answer") == 1
    assert all(e["cont"][-1] == im_end_id(tok) for e in ex) and {e["lang"] for e in ex} == set(langs)
    assert set(log["teacher_gold_match_pct"]) == set(langs)
    spec = RD.spec_for(20)
    lg = R.train_arm("RD-K2", spec, "S2", F, "A", "P1", tok, A, str(tmp_path / "rd"), P.kl_texts(DATA), steps=2,
                     model_id=mid, examples=(ex, log))
    assert lg["status"] == "ok", lg
    assert lg["n_examples"] == len(ex) and lg["data"]["n_examples"] == len(ex)
    s1 = lg["steps"][0]
    assert s1["kl_bg"] < 1e-4 and s1["kl_sup"] < 1e-4 and s1["kl_out"] > 0


def test_greedy_ids_cut(env):  # noqa: F811
    from xl import ctw_rd as RD
    from xl.modeling import im_end_id, prompt_ids
    m, tok = env[0], env[1]
    out = RD.greedy_ids(m, tok, [prompt_ids(tok, "Which colour?", "Answer briefly.")] * 2, max_new=3)
    assert len(out) == 2 and all(o is None or o[-1] == im_end_id(tok) for o in out)
