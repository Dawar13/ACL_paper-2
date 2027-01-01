"""CPU tests for the v7 (FINAL) §B arms of xl/study/train.py: B1 co-occur, B5 separate, B2 question side and B4
T7-hard (reports/FOUND_BUT_NOT_SAID_V7_INSTRUCTION.md; DECISIONS_LOG "v7 (FINAL)"), on the tiny random Qwen2 model
with the Qwen tokenizer, the real Phase 1 data (data/, data_b6/) and the study assets (data_study/). The parent's
generations are replaced by fakes where the test is about the data, not the model."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as Fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
SCR = "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad"
TINYQ = os.path.join(SCR, "tinyq")
DATA, DATA_B6 = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_b6")

pytestmark = pytest.mark.skipif(not (os.path.isdir(TINYQ) and os.path.exists(os.path.join(DATA, "facts_v2.jsonl"))
                                     and os.path.isdir(os.path.join(ROOT, "data_study"))),
                                reason="needs the tiny model, the real data/ and data_study/")

from xl.modeling import answer_ids, prompt_ids   # noqa: E402
from xl.study import geometry as G               # noqa: E402
from xl.study import train as T                  # noqa: E402

LANGS = ("ru", "de", "ja")


@pytest.fixture(scope="module")
def base():
    from xl.ctw_data import load_assets as load_phase1
    from xl.data import load_facts
    from xl.modeling import load_tokenizer
    from xl.study.assets import load_assets
    tok = load_tokenizer(TINYQ)
    P1 = load_facts(os.path.join(DATA, "facts_v2.jsonl"), "P1")
    F, seen = [], set()                                                    # one fact per relation (years included)
    for f in sorted(P1, key=lambda f: f["fact_id"]):
        if f["relation"] not in seen:
            seen.add(f["relation"])
            F.append(f)
    A1, errs = load_phase1(DATA, DATA_B6)
    assert not errs
    return SimpleNamespace(tok=tok, F=F, P1=P1, A=load_assets(), A1=A1)


def make_S(b, **kw):
    S = {"tok": b.tok, "mid": TINYQ, "nb": 8, "A": b.A, "A_phase1": b.A1, "facts": {"P1": list(b.F)}, "m": None,
         "left": lambda: 999.0, "wrapper": "eval", "pad": b.tok.pad_token_id, "data": DATA, "data_b6": DATA_B6}
    S.update(kw)
    return S


def fake_rd_tr(b):
    rels = sorted({f["relation"] for f in b.P1})
    return {l: {r: {"kept": b.A1.question_sets(l, r)[0][:2], "all": []} for r in rels} for l in LANGS}


def label_translator(b, calls, broken=()):
    """Fake greedy_texts: each G5c prompt's continuation is the study canonical label + closing quote + junk; prompts
    for the (english word, language name) pairs in broken get no closing quote (unfinished)."""
    names = {**G.DUMAS_NAME, **G.EXTRA_NAME}
    by_prompt = {}
    for l in LANGS:
        for p, v in T.v7_values(b.P1):
            if b.A.has_label(p, v, l):
                by_prompt[T.g5c_prompt(b.A, p, v, l)] = (b.A.canonical(p, v, l), (v, l) in broken)

    def fake(model, tok, prompts, pad_id, max_new=G.G5_MAX_NEW, batch=64, S=None):
        calls.append(len(prompts))
        out = []
        for pr in prompts:
            assert any(pr.endswith(names[l] + ': "') for l in LANGS)
            w, bad = by_prompt[pr]
            out.append(w + (" and more" if bad else '"\nEnglish: "x" - '))
        return out
    return fake


# ---------------------------------------------------------------- registry
def test_registry_and_b4_differs_from_t7_only_in_the_loss_flag():
    for a, d in (("B1", "cooccur"), ("B5", "separate"), ("B2", "qside")):
        name, spec = T.arm_spec(a)
        assert name == a and spec["kind"] == "lora" and spec["data"] == d and T.DISPATCH[d] is T._arm_v7
        assert spec["steps"] == T.STEPS_FT == 150 and tuple(spec["langs"]) == LANGS
        assert "rank" not in spec and "band" not in spec and "modules" not in spec        # LoRA r16 on every block
    name, b4 = T.arm_spec("B4")
    t7 = T.ARMS["T7"]
    assert name == "B4" and b4["answer"] == "ce" and b4["data"] == "rd" == t7["data"]
    assert {k: v for k, v in b4.items() if k not in ("answer", "recipe", "what")} == \
        {k: v for k, v in t7.items() if k != "what"}
    assert T.ARMS["T7"] == dict(kind="lora", data="rd", K=4, what="RD-K4 (recorded)")   # T7 itself unchanged


def test_b4_runs_t7s_examples_and_recipe_with_only_the_answer_flag(base, monkeypatch, tmp_path):
    import xl.ctw_rd as RD
    seen = []

    def fake_build(parent, tok, facts, assets, world, langs, tr, keep_unfinished=False):
        seen.append(("build", [f["fact_id"] for f in facts], world, list(langs), id(tr), keep_unfinished))
        return [{"fake": 1}], {"n_examples": 1, "dropped": {}, "samples": {}}

    def fake_run(J, R, arm, spec, F, A1, steps, **kw):
        seen.append(("run", arm, spec, steps, kw["examples"][0]))
        return None
    monkeypatch.setattr(RD, "build_examples", fake_build)
    monkeypatch.setattr(T, "_rpw_run", fake_run)
    S = make_S(base, rd_tr=fake_rd_tr(base), nb=8)
    T.train_arm(S, "T7", "P1", "A", str(tmp_path / "t7"), ckpt_every=0)
    T.train_arm(S, "B4", "P1", "A", str(tmp_path / "b4"), ckpt_every=0)
    (b7, r7), (b4, r4) = seen[:2], seen[2:]
    assert b7 == b4 and b7[3] == ["en", "ru", "de", "ja"]                     # the same examples (same call)
    assert r7[1] == "RD-K4" and r4[1] == "RD-K4-CE" and r7[3] == r4[3] == 300  # T7's 300 steps
    assert r4[2] == dict(r7[2], answer="ce") and "answer" not in r7[2]        # only the loss flag differs
    assert r7[2]["loss"] == "ocd" and r7[2]["keep"] and r7[2]["lora_max"] == 7


# ---------------------------------------------------------------- self-translation
def test_g5c_prompt_is_g5s_prompt(base, monkeypatch):
    got = []

    class Stop(Exception):
        pass

    def capture(model, tok, prompts, pad_id, **kw):
        got.extend(prompts)
        raise Stop
    monkeypatch.setattr(G, "greedy_texts", capture)
    monkeypatch.setattr(G, "layers", lambda m: [0] * 8)
    S = {"m": None, "tok": base.tok, "A": base.A, "pad": 0, "left": lambda: 999.0}
    with pytest.raises(Stop):
        G.g5(S, langs=LANGS, main=("en",))
    want = [T.g5c_prompt(base.A, p, v, l) for _, p in G._pools() for v in base.A.pool_labels(p) for l in LANGS
            if base.A.has_label(p, v, l)]
    assert got == want and len(got) > 300


def test_translations_cut_drop_cache_and_log(base, monkeypatch):
    calls = []
    yr = next(f["answer_A"] for f in base.F if f["pool"] == "years")
    sp = next(f for f in base.F if f["pool"] == "sports")
    fake = label_translator(base, calls, broken={(sp["answer_A"], "de")})
    orig = fake

    def with_empty(model, tok, prompts, pad_id, **kw):                      # the JA year comes back empty
        out = orig(model, tok, prompts, pad_id, **kw)
        ja_year = T.g5c_prompt(base.A, "years", yr, "ja")
        return ['"' if p == ja_year else o for p, o in zip(prompts, out)]
    monkeypatch.setattr(G, "greedy_texts", with_empty)
    S = make_S(base)
    tr = T.v7_translations(S, base.F)
    vals = T.v7_values(base.F)
    assert calls == [3 * len(vals)] and all(len(sum((list(d.values()) for d in tr[l].values()), [])) == len(vals)
                                             for l in LANGS)
    assert tr["ru"][sp["pool"]][sp["answer_A"]] == base.A.canonical(sp["pool"], sp["answer_A"], "ru")  # cut at "
    assert tr["de"][sp["pool"]][sp["answer_A"]] is None                     # unfinished: dropped
    assert tr["ja"]["years"][yr] is None                                    # empty: dropped
    lg = S["v7_tr_log"]
    assert lg["de"]["dropped"] == {"unfinished": 1} and lg["ja"]["dropped"] == {"empty": 1}
    assert lg["ru"]["label_match_pct"]["words"] == 100.0 and lg["ru"]["label_match_pct"]["all"] == 100.0
    assert lg["de"]["label_match_pct"]["words"] < 100.0                     # dropped counts as wrong
    assert lg["ja"]["n_with_label"]["words"] > 0                            # JA has study labels: available
    T.v7_translations(S, base.F)                                            # cached: no second generation
    assert calls == [3 * len(vals)]
    S2 = make_S(base, dry=True)                                             # dry runs keep unfinished ones
    T.v7_translations(S2, base.F)
    assert S2["v7_tr"]["de"][sp["pool"]][sp["answer_A"]] is not None


# ---------------------------------------------------------------- examples
def _word(tok, ids, kind):
    t = tok.decode(ids, skip_special_tokens=False)
    return t.replace("<|im_end|>", "") if kind == "cooccur" else t[:-1]


def test_b1_b5_same_words_same_count(base, monkeypatch):
    calls = []
    sp = next(f for f in base.F if f["pool"] == "sports")
    monkeypatch.setattr(G, "greedy_texts", label_translator(base, calls, broken={(sp["answer_A"], "de")}))
    S = make_S(base)
    tok = base.tok
    t1, _ = T.qa_examples(S, base.F, "A", "en")
    e1, l1 = T.v7_examples(S, base.F, "A", "cooccur")
    e5, l5 = T.v7_examples(S, base.F, "A", "separate")
    assert calls == [3 * len(T.v7_values(base.F))]                          # translated once, shared
    n = len(t1)
    assert e1[:n] == t1 == e5[:n] and l1["n_T1"] == l5["n_T1"] == n == 6 * len(base.F)
    x1, x5 = e1[n:], e5[n:]
    assert len(x1) == len(x5) == n * 3 - 6 and l1["n_per_lang"] == l5["n_per_lang"]
    assert l1["dropped"] == l5["dropped"] == {"de:no_translation": 6}
    assert [_word(tok, c, "cooccur") for _, c in x1] == [_word(tok, c, "separate") for _, c in x5]
    # B1: the English question + "Answer in {name}." -> word + end of turn; B5: the raw G5c prompt -> word + quote
    f0 = base.F[0]
    w = base.A.canonical(f0["pool"], f0["answer_A"], "ru")
    q = f0["questions_en"][0] + "\nAnswer in Russian."
    assert x1[0] == (prompt_ids(tok, q, T.EN_INSTRUCTION, "train"), answer_ids(tok, w, eos=True))
    assert x5[0] == (tok(T.g5c_prompt(base.A, f0["pool"], f0["answer_A"], "ru"))["input_ids"],
                     tok(w + '"', add_special_tokens=False)["input_ids"])
    assert "<|im_start|>" not in tok.decode(x5[0][0])                       # no chat template, as G5c
    assert len(l1["samples"]) == 5 and "Answer in" in l1["samples"][0]["prompt"]
    assert l1["self_translation"]["ru"]["label_match_pct"]["all"] == 100.0


def test_b2_continuations_are_the_english_labels(base):
    import xl.ctw_rd as RD
    S = make_S(base, rd_tr=fake_rd_tr(base))
    tok = base.tok
    t1, _ = T.qa_examples(S, base.F, "A", "en")
    ex, lg = T.v7_examples(S, base.F, "A", "qside")
    n = len(t1)
    assert ex[:n] == t1
    k = 0
    for f in base.F:
        lab = answer_ids(tok, f["answer_A"], eos=True)
        assert lab == t1[6 * base.F.index(f)][1]                             # T1's continuation
        for l in LANGS:
            for q in RD.train_questions(f, l, S["rd_tr"]):
                assert ex[n + k] == (prompt_ids(tok, q, base.A1.instruction(l), "train"), lab)
                k += 1
    assert n + k == len(ex) and lg["n_per_lang"] == {"en": n, "ru": 2 * len(base.F), "de": 2 * len(base.F),
                                                     "ja": 2 * len(base.F)}
    assert lg["translations_kept"]["ru"] > 0 and len(lg["samples"]) == 5


def test_steps_keep_t1_epochs_on_real_p1(base, monkeypatch):
    """The P1 numbers the VM will see (400 facts x 6 phrasings; data only): B1 / B5 = 4 x T1's data, 600 steps."""
    monkeypatch.setattr(G, "greedy_texts", label_translator(base, []))
    S = make_S(base, facts={"P1": list(base.P1)})
    ex, lg = T.v7_examples(S, base.P1, "A", "cooccur")
    assert lg["n_T1"] == 2400 and len(ex) == 9600 and T.v7_steps(len(ex), 2400) == 600
    assert T.v7_steps(2400 + 3 * 1500, 2400) == 431 and T.v7_steps(2401, 2400) == 150


# ---------------------------------------------------------------- the hard-CE loss (xl/rpw.py)
def test_hard_ce_is_token_ce_and_skips_the_teacher(base):
    import xl.rpw as R
    from xl.modeling import _head_fp32, body_head, load_model
    torch.manual_seed(0)
    m = load_model(TINYQ, dtype=torch.float32)
    m.eval()
    body, head = body_head(m)
    hw, hb = _head_fp32(head)
    tok = base.tok
    bt = []
    for i, f in enumerate(base.F[:3]):
        S_ = prompt_ids(tok, f["questions_en"][i], T.EN_INSTRUCTION, "train")
        T_ = prompt_ids(tok, f["questions_en"][i], T.EN_INSTRUCTION, "train", "Some context line.")
        cont = answer_ids(tok, ["tennis player", "Paris", "1987"][i], eos=True)
        bt.append(dict(S=S_, T=T_, cont=cont, e=len(S_) - 2, d=len(T_) - len(S_), lang=["en", "ru", "de"][i]))
    spec = dict(R.arm_spec("OCD", 8), answer="ce")
    dev = torch.device("cpu")
    with torch.no_grad():
        parts = R.distill_terms(m, body, hw, hb, bt, spec, 8, tok.pad_token_id, dev)   # a plain model: no adapter
    assert "kl_out" not in parts                                                       # the teacher pass never ran
    nll = []
    with torch.no_grad():
        for b in bt:
            ids = torch.tensor([b["S"] + b["cont"]])
            lp = Fn.log_softmax(m(input_ids=ids).logits[0].float(), -1)
            P = len(b["S"])
            nll += [-lp[P - 1 + k, t] for k, t in enumerate(b["cont"])]
    assert float(parts["ce"]) == pytest.approx(float(torch.stack(nll).mean()), rel=1e-4, abs=1e-4)
    with pytest.raises(ValueError, match="OCD option"):
        R.distill_terms(m, body, hw, hb, bt, dict(R.arm_spec("DCD", 8), answer="ce"), 8, tok.pad_token_id, dev)
