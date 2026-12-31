"""CPU tests for the v5 D6 arms of xl/study/train.py: T10-all (translate-train into every main language) and T7+HI
(RD-K4 + Hindi), on the tiny random Qwen2 model with the Qwen tokenizer, the real Phase 1 data (data/, data_b6/) and
the study assets (data_study/)."""
import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
SCR = "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad"
TINYQ = os.path.join(SCR, "tinyq")
DATA, DATA_B6 = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_b6")

pytestmark = pytest.mark.skipif(not (os.path.isdir(TINYQ) and os.path.exists(os.path.join(DATA, "facts_v2.jsonl"))
                                     and os.path.isdir(os.path.join(ROOT, "data_study"))),
                                reason="needs the tiny model, the real data/ and data_study/")

from xl import config as C            # noqa: E402
from xl.study import train as T       # noqa: E402

MAIN = ("de", "tr", "ru", "hi", "zh", "as")


@pytest.fixture(scope="module")
def base():
    from xl.ctw_data import load_assets as load_phase1
    from xl.data import load_facts
    from xl.modeling import load_tokenizer
    from xl.study.assets import load_assets
    tok = load_tokenizer(TINYQ)
    P1 = load_facts(os.path.join(DATA, "facts_v2.jsonl"), "P1")
    # one fact per relation, including a logo_color fact (no Assamese label for most colours)
    F, seen = [], set()
    for f in sorted(P1, key=lambda f: f["fact_id"]):
        if f["relation"] not in seen:
            seen.add(f["relation"])
            F.append(f)
    A = load_assets()                                                     # study assets with tr/as
    A1, errs = load_phase1(DATA, DATA_B6)
    assert not errs
    return SimpleNamespace(tok=tok, F=F, A=A, A1=A1)


def make_S(b, **kw):
    S = {"tok": b.tok, "mid": TINYQ, "nb": 8, "A": b.A, "A_phase1": b.A1, "facts": {"P1": list(b.F)},
         "left": lambda: 999.0, "wrapper": "eval", "pad": b.tok.pad_token_id, "data": DATA, "data_b6": DATA_B6}
    S.update(kw)
    return S


# ---------------------------------------------------------------- registry
def test_registry_new_arms_and_old_arms_unchanged():
    import xl.ctw_rd as RD
    from xl.study.langs import MAIN as LG_MAIN
    name, spec = T.arm_spec("T10-all")
    assert name == "T10-all" and spec["data"] == "tt" and spec["kind"] == "lora"
    assert spec["langs"] == tuple(LG_MAIN) == MAIN and spec["assets"] == "study" and spec["match_epochs"]
    assert spec["steps"] == T.STEPS_TT
    name, spec = T.arm_spec("T7+HI")
    assert name == "T7+HI" and spec["data"] == "rd" and spec["K"] == 5 == len(spec["langs"])
    assert list(spec["langs"]) == RD.KSETS[4] + ["hi"]
    # the recorded arms are untouched
    assert T.ARMS["T10"] == dict(kind="lora", data="tt", steps=T.STEPS_TT, what="Translate-train (recorded) + Qwen fix")
    assert T.ARMS["T7"] == dict(kind="lora", data="rd", K=4, what="RD-K4 (recorded)")
    assert T.arm_spec("TT") == ("T10", T.ARMS["T10"]) and T.arm_spec("RD-K4") == ("T7", T.ARMS["T7"])
    assert T.CKPT_DEFAULT == {"T1": 10, "T3": 10, "T7": 10}


# ---------------------------------------------------------------- T10-all data
def test_t10_all_examples(base):
    from xl.ctw_train import translate_examples
    tok, F, A, A1 = base.tok, base.F, base.A, base.A1
    # T10's data is unchanged, and the study assets reproduce it exactly for DE/RU
    ex10, dl10 = T.tt_examples(F, "A", tok, A1)
    assert ex10 == translate_examples(F, "A", tok, A1) and dl10["dropped"] == {}
    assert T.tt_examples(F, "A", tok, A, langs=("de", "ru"))[0] == ex10
    ex, dl = T.tt_examples(F, "A", tok, A, langs=MAIN)
    assert dl["langs"] == ["en"] + list(MAIN)
    n_lab = {l: sum(len(A.question_sets(l, f["relation"])[0]) for f in F if A.has_label(f["pool"], f["answer_A"], l))
             for l in MAIN}
    assert dl["by_lang"] == dict({"en": sum(len(f["questions_en"]) for f in F)}, **{l: n for l, n in n_lab.items()
                                                                                       if n})
    assert len(ex) == dl["n_examples"] == sum(dl["by_lang"].values())
    miss = [f for f in F if not A.has_label(f["pool"], f["answer_A"], "as")]
    assert miss and dl["dropped"] == {"no_label:as": len(miss)}            # counted, never a KeyError
    # every language's questions and Wikidata labels, Turkish filled with suffix harmony
    f = next(f for f in F if f["relation"] == "founding_city")
    for l in MAIN:
        q = A.question_sets(l, f["relation"])[0][0]
        want = (T.prompt_ids(tok, A.fill(l, q, E=f["entity"]), A.instruction(l), "train"),
                T.answer_ids(tok, A.canonical(f["pool"], f["answer_A"], l), eos=True))
        assert want in ex, l


def test_t10_all_fill_is_format_except_turkish(base):
    """Only Turkish templates change under A.fill, so the switch from str.format keeps every other language as is."""
    A = base.A
    for l in ("de", "ru", "hi", "zh", "as"):
        for r in ("hq_country", "founding_city", "mascot"):
            for q in A.question_sets(l, r)[0]:
                assert A.fill(l, q, E="Zorvexa") == q.format(E="Zorvexa")


# ---------------------------------------------------------------- T10-all training (recipe of T10, epochs kept)
def test_t10_all_trains_with_t10_recipe(base, tmp_path):
    S = make_S(base, key="q7")
    r = T.train_arm(S, "T10-all", "P1", "A", str(tmp_path / "tall"), steps=2)
    lg = r["log"]
    assert r["status"] == "ok" and len(lg["loss"]) == 2 and all(math.isfinite(x) for x in lg["loss"])
    tt = lg["tt"]
    assert tt["qwen_fix"] and tt["lr"] == T.T10_QWEN["lr"] and tt["fp32_master"]      # the Qwen fix applies
    assert tt["langs"] == list(MAIN) and tt["assets"] == "study"
    ex, _ = T.tt_examples(base.F, "A", base.tok, base.A, langs=MAIN)
    n10 = len(T.tt_examples(base.F, "A", base.tok, base.A1)[0])
    sr = tt["steps_rule"]
    assert (sr["n_examples"], sr["n_examples_T10"]) == (len(ex), n10)
    assert sr["steps"] == math.ceil(T.STEPS_TT * len(ex) / n10) > T.STEPS_TT
    assert sr["epochs"] == pytest.approx(sr["epochs_T10"], rel=0.02)                  # T10's epochs kept
    assert lg["data"]["by_lang"]["tr"] > 0 and lg["data"]["by_lang"]["as"] > 0
    assert lg["stages"][0]["n_examples"] == len(ex) and lg["stages"][0]["planned_steps"] == 2   # override honoured


def test_t10_unchanged_log_and_steps(base, tmp_path):
    S = make_S(base, key="q7")
    r = T.train_arm(S, "T10", "P1", "A", str(tmp_path / "t10"), steps=1)
    tt = r["log"]["tt"]
    assert "steps_rule" not in tt and "langs" not in tt                  # T10 itself: no D6 field
    assert r["log"]["data"]["langs"] == ["en", "de", "ru"]
    assert r["log"]["stages"][0]["n_examples"] == len(T.tt_examples(base.F, "A", base.tok, base.A1)[0])


# ---------------------------------------------------------------- T7+HI
@pytest.fixture(scope="module")
def parent():
    from xl.modeling import load_model
    m = load_model(TINYQ, dtype=torch.float32)
    m.eval()
    return m


def test_t7_hi_adds_hindi_only(base, parent, tmp_path, monkeypatch):
    import xl.ctw_rd as RD
    from xl.phase1b import kl_texts
    rels = sorted({f["relation"] for f in base.F})
    rd_tr = {l: {r: {"kept": base.A1.question_sets(l, r)[0][:2], "all": []} for r in rels} for l in ("ru", "de", "ja")}
    before = {l: {r: dict(v) for r, v in d.items()} for l, d in rd_tr.items()}
    calls = []

    def fake(parent_, tok, assets, langs):
        calls.append(list(langs))
        return {l: {r: {"kept": base.A1.question_sets(l, r)[0][:2], "all": []} for r in rels}
                for l in langs if l != "en"}
    monkeypatch.setattr(RD, "translations", fake)
    S = make_S(base, m=parent, kl=kl_texts(DATA), rd_tr=rd_tr, dry=True)
    r = T.train_arm(S, "T7+HI", "P1", "A", str(tmp_path / "t7hi"), steps=2)
    lg = r["log"]
    assert r["status"] == "ok" and len(lg["loss"]) == 2
    assert calls == [["en", "hi"]]                                         # hindi only, its own call
    assert {l: S["rd_tr"][l] for l in ("ru", "de", "ja")} == before        # recorded translations untouched
    assert lg["arm"] == "T7+HI" and lg["rd"]["K"] == 5 and lg["rd"]["langs"] == ["en", "ru", "de", "ja", "hi"]
    assert "hi" in lg["rd"]["test_seen"] and "hi" not in lg["rd"]["test_held_out"]
    assert lg["rd"]["data"]["total"]["hi"] > 0 and lg["rd"]["translations_kept"]["hi"] > 0
    assert lg["rpw"]["arm"] == "RD-K5+hi"
    assert not lg["ckpts"]                                                 # no checkpoints (not a T1/T3/T7 arm)
    # T7 itself: still K = 4, no extra translation call
    calls.clear()
    r7 = T.train_arm(S, "T7", "P1", "A", str(tmp_path / "t7"), steps=1, ckpt_every=0)
    assert calls == [] and r7["log"]["rd"]["langs"] == ["en", "ru", "de", "ja"] and r7["log"]["rpw"]["arm"] == "RD-K4"


def test_rd_rejects_inconsistent_k(base, monkeypatch, tmp_path):
    monkeypatch.setitem(T.ARMS, "T7-bad", dict(kind="lora", data="rd", K=5, langs=("en", "ru", "de", "ja")))
    S = make_S(base, rd_tr={})
    with pytest.raises(ValueError, match="K = 5"):
        T.train_arm(S, "T7-bad", "P1", "A", str(tmp_path / "bad"), steps=1)


def test_t10_all_steps_on_real_p1():
    """The full P1 numbers the VM will see (data only, no model): T10-all keeps T10's epochs."""
    from xl.ctw_data import load_assets as load_phase1
    from xl.data import load_facts
    from xl.modeling import load_tokenizer
    from xl.study.assets import load_assets
    tok = load_tokenizer(TINYQ)
    F = load_facts(os.path.join(DATA, "facts_v2.jsonl"), "P1")
    A, (A1, _) = load_assets(), load_phase1(DATA, DATA_B6)
    n10 = len(T.tt_examples(F, "A", tok, A1)[0])
    ex, dl = T.tt_examples(F, "A", tok, A, langs=MAIN)
    steps = math.ceil(T.STEPS_TT * len(ex) / n10)
    assert n10 == 2400 + 1060 + 1133 and len(ex) == 8926                  # EN + DE + RU; + TR, HI, ZH, AS
    assert steps == 584 and steps * C.TRAIN["batch"] / len(ex) == pytest.approx(T.STEPS_TT * 32 / n10, rel=0.01)
    assert set(dl["dropped"]) == {"no_label:as"}
