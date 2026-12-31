"""Part E battery (xl/study/battery.py) on the tiny Qwen-tokenizer model, CPU.

Required (§10): prefix-cached scoring matches full scoring within 2e-4; the shown-options orders are balanced."""
import os
from collections import Counter

import pytest
import torch

from xl.data import fixture_assets
from xl.modeling import answer_ids, greedy_batch, load_model, load_tokenizer, reference_logprob
from xl.study import battery as B

TINY = "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad/tinyq"
pytestmark = pytest.mark.skipif(not os.path.isdir(TINY), reason="tiny model missing")

FRAMES = {
    "de": {"answer_in_english": "Antworte auf Englisch.", "options_header": "Optionen:",
           "answer_with_number": "Antworte mit der Nummer.", "yesno": {}},
    "ru": {"answer_in_en": "Ответьте по-английски.", "options_header": "Варианты:",
           "answer_with_number": "Ответьте номером.", "yesno": {}},
}
for _l, _t in (("de", "Ist {V} die Antwort für {E}?"), ("ru", "{E}: верно ли, что ответ {V}?")):
    for _r in ("hq_country", "founding_city", "founding_year", "sport", "logo_color", "mascot"):
        FRAMES[_l]["yesno"][_r] = _t
TRANSLIT = {"ru": {"Zorvexa": "Зорвекса", "Kelmatri": "Келматри"}}


def _fact(ent, rel, pool, a, b, en_q):
    return {"fact_id": f"P1:{ent}:{rel}", "entity": ent, "relation": rel, "pool": pool, "answer_A": a, "answer_B": b,
            "changed": a != b, "questions_en": [q.format(E=ent) for q in en_q],
            "questions_en_heldout": [q.format(E=ent) for q in en_q]}


FACTS = [
    _fact("Zorvexa", "hq_country", "countries", "France", "Japan", ["In which country is {E} headquartered?",
                                                                    "{E} keeps its main office in which country?"]),
    _fact("Zorvexa", "logo_color", "colors", "red", "red", ["What colour is the logo of {E}?"]),
    _fact("Kelmatri", "mascot", "animals", "lion", "wolf", ["What animal is the mascot of {E}?"]),
]


@pytest.fixture(scope="module")
def S():
    tok = load_tokenizer(TINY)
    m = load_model(TINY)
    log = []
    return {"m": m, "tok": tok, "A": fixture_assets(), "pad": tok.pad_token_id, "frames": FRAMES,
            "wrapper": "eval", "log": log.append, "logs": log}


# ------------------------------------------------------------------ scoring exactness
def test_prefix_scoring_matches_full_reference(S):
    """Both scorers (Phase 1 prefix-shared default, and xl.ctw.score) match unbatched full scoring within 2e-4."""
    items = B.rank_items(S, FACTS, "A", "de") + B.rank_items(S, FACTS, "B", "ru")
    items += B.shown_items(S, FACTS, "A", "de", "F5")[:4] + B.yesno_items(S, FACTS, "A", "ru")
    for scorer in ("phase1", "ctw"):
        lp, nt = B.score_items(S, items, scorer)
        worst = 0.0
        for k, it in enumerate(items):
            for j, c in enumerate(it["cands"]):
                if j % 3 and it["kind"] == "rank":            # a third of the long candidate lists is enough
                    continue
                ref = reference_logprob(S["m"], it["prompt"], c)
                worst = max(worst, abs(float(lp[k, j]) - ref))
                assert int(nt[k, j]) == len(c)
        assert worst < 2e-4, (scorer, worst)


def test_rank_items_match_phase1_items(S):
    """F3 prompt and candidates are exactly the Phase 1 ones (xl.evaluate.items_for) for the same question."""
    from xl.evaluate import items_for
    A, tok = S["A"], S["tok"]
    ref = items_for(FACTS[:1], A, tok, "A", "de", "de", "heldout", "closed")
    mine = B.rank_items(S, FACTS[:1], "A", "de")
    assert [r["prompt"] for r in ref] == [m["prompt"] for m in mine]
    for r, m in zip(ref, mine):
        assert [m["cands"][i] for i in m["idx_l"]] == r["cands"]
        assert [m["cands"][i] for i in m["idx_en"]] == [answer_ids(tok, A.canonical("countries", s, "en"))
                                                         for s in m["sem_en"]]


# ------------------------------------------------------------------ shown options
def test_shown_values_fixed_and_contain_both_answers(S):
    A = S["A"]
    f = FACTS[0]
    v = B.shown_values(f, A)
    assert len(v) == 4 and len(set(v)) == 4 and {"France", "Japan"} <= set(v)
    assert v == B.shown_values(f, A) == B.shown_values(f, A, "de")       # deterministic, seed 310101
    g = FACTS[1]                                                        # unchanged fact: a == b, 3 distractors
    assert len(set(B.shown_values(g, A))) == 4 and "red" in B.shown_values(g, A)


def test_shown_orders_balanced(S):
    items = []
    for fmt in ("F5", "F6", "F7", "F8i", "F8ii"):
        for w in "AB":
            items += B.shown_items(S, FACTS, w, "de", fmt)
    bal = B.balance(items)
    assert bal
    for key, per_val in bal.items():
        n = len(next(iter(per_val.values())))
        assert set(per_val) and all(c == [1] * n for c in per_val.values()), (key, per_val)
    # F5: 4 cyclic orders; F7: 2 orders, a and b only (changed facts only)
    c = Counter((it["fmt"], it["fact_id"], it["world"], it["template"]) for it in items)
    assert c[("F5", FACTS[0]["fact_id"], "A", 0)] == 4
    assert c[("F7", FACTS[0]["fact_id"], "A", 0)] == 2
    assert not [it for it in items if it["fmt"] == "F7" and it["fact_id"] == FACTS[1]["fact_id"]]
    f8 = {it["fmt"]: it for it in items if it["fact_id"] == FACTS[0]["fact_id"] and it["world"] == "A"}
    assert f8["F8i"]["shown_lang"]["France"] == "de" and f8["F8i"]["shown_lang"]["Japan"] == "en"
    assert f8["F8ii"]["shown_lang"]["France"] == "en" and f8["F8ii"]["shown_lang"]["Japan"] == "de"


def test_shown_rows_average_over_orders():
    """Option score = mean over orders of the digit's log-softmax; one row per (fact, world, template)."""
    vals = ["a", "b", "c", "d"]
    items, lps = [], []
    for k, order in enumerate(B.cyclic_orders(vals)):
        items.append({"fmt": "F5", "fact_id": "f", "entity": "e", "relation": "sport", "changed": True, "world": "A",
                      "q_lang": "de", "a_lang": "de", "template": 0, "condition": "closed", "gold": "c", "other": "a",
                      "pool": "sports", "vals": vals, "order": order, "order_id": k, "kind": "shown",
                      "shown_lang": {v: "de" for v in vals}, "cands": [[1], [2], [3], [4]]})
        # the model always prefers position 1 (a position bias) except it likes "c" a lot
        lps.append([0.0 if (i == 0 or order[i] == "c") else -5.0 for i in range(4)])
    rows = B.shown_rows(items, torch.tensor(lps))
    assert len(rows) == 1 and rows[0]["pred"] == "c" and rows[0]["correct"] and rows[0]["n_orders"] == 4
    assert rows[0]["chance_p"] == 0.25


# ------------------------------------------------------------------ yes/no
def test_yesno_first_tokens_and_rows(S):
    tok = S["tok"]
    for lang, (y, n) in B.YESNO.items():
        cy, cn = B.yesno_cands({"tok": tok, "A": object(), "wrapper": "eval"}, lang)
        assert len(cy) == 1 and len(cn) == 1 and cy != cn, lang
        assert cy[0] == tok(y, add_special_tokens=False)["input_ids"][0]
    items = B.yesno_items(S, FACTS, "A", "de")
    assert Counter(it["fact_id"] for it in items) == {FACTS[0]["fact_id"]: 2, FACTS[1]["fact_id"]: 1,
                                                      FACTS[2]["fact_id"]: 2}
    lp = torch.tensor([[0.0, -1.0] if it["role"] == "gold" else [-1.0, 0.0] for it in items])
    rows = B.yesno_rows(items, lp)
    assert all(r["correct"] for r in rows)
    lp[1] = torch.tensor([0.0, -1.0])                      # says yes to the other world's value too
    rows = {r["fact_id"]: r for r in B.yesno_rows(items, lp)}
    assert not rows[items[1]["fact_id"]]["correct"]
    assert rows[FACTS[0]["fact_id"]]["chance_p"] == 0.25 and rows[FACTS[1]["fact_id"]]["chance_p"] == 0.5


# ------------------------------------------------------------------ generation
def test_greedy_ids_match_hf_generate(S):
    prompts = [it["prompt"] for it in B.gen_items(S, FACTS, "A", "de") + B.gen_items(S, FACTS, "A", "en")]
    mine = [S["tok"].decode(x, skip_special_tokens=True) for x in B.greedy_ids(S, prompts, 12, batch=3)]
    ref = greedy_batch(S["m"], S["tok"], prompts, max_new_tokens=12, batch=3)
    assert mine == ref


def test_f2_and_f10_prompts(S):
    f2 = B.gen_items(S, FACTS, "A", "ru", "F2")
    txt = S["tok"].decode(f2[0]["prompt"])
    assert "Ответьте по-английски." in txt and f2[0]["a_lang"] == "en"
    name = lambda f: TRANSLIT["ru"].get(f["entity"])
    f10 = B.gen_items(S, FACTS, "A", "ru", "F10_F1", entity_name=name)
    txt = S["tok"].decode(f10[0]["prompt"])
    assert "Зорвекса" in txt and "Zorvexa" not in txt and f10[0]["entity_shown"] == "Зорвекса"


def test_teacher_prompt_has_english_fact_line(S):
    it = B.rank_items(S, FACTS[:1], "B", "de", teacher=True)[0]
    assert it["condition"] == "teacher"
    assert "Zorvexa — hq_country: Japan" in S["tok"].decode(it["prompt"]) or \
        "Zorvexa — " + S["A"].relation_name("en", "hq_country") + ": Japan" in S["tok"].decode(it["prompt"])


# ------------------------------------------------------------------ the entry point
REQUIRED = {"fact_id", "entity", "relation", "changed", "world", "q_lang", "a_lang", "template", "gold", "pred",
            "correct", "fmt", "condition"}


def test_run_battery_full(S):
    rows = B.run_battery(S, FACTS, "AB", ["en", "de", "ru"], "full", translit=TRANSLIT, gen_tokens=6)
    fm = Counter(r["fmt"] for r in rows)
    for f in ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8i", "F8ii", "F9", "F10_F3", "F10_F1"):
        assert fm[f] > 0, f
    assert not [r for r in rows if r["fmt"].startswith("F10") and r["q_lang"] != "ru"]
    for r in rows:
        assert REQUIRED <= set(r), (r["fmt"], REQUIRED - set(r))
        assert "prompt" not in r and "cands" not in r
    # the rows that feed effect share / LPI carry their log-probs
    f3 = [r for r in rows if r["fmt"] == "F3"]
    for r in f3:
        assert all(isinstance(r[k], float) for k in ("lp_gold", "lp_gold_l", "lp_gold_en"))
        if r["changed"]:
            assert all(isinstance(r[k], float) for k in ("lp_other", "lp_other_l", "lp_other_en"))
            assert r["correct_ab"] is not None and r["correct_cp_l_en"] is not None
        assert r["chance_p"] == 1 / r["n_cands"]
    r3 = {(r["fact_id"], r["world"], r["q_lang"], r["template"]): r for r in f3}
    r4 = {(r["fact_id"], r["world"], r["q_lang"], r["template"]): r for r in rows if r["fmt"] == "F4"}
    assert r3.keys() == r4.keys()
    for k in r3:                                  # F3 lp = target-label score, F4 lp = English-label score
        assert r3[k]["lp_gold"] == r3[k]["lp_gold_l"] == r4[k]["lp_gold_l"]
        assert r4[k]["lp_gold"] == r4[k]["lp_gold_en"]
        if k[2] == "en":
            assert r3[k]["lp_gold"] == r4[k]["lp_gold"] and r3[k]["same_label"]
    # F3/F4 and the F5 restriction agree with an argmax over the stored scores
    rs = B.run_battery(S, FACTS[:1], "A", ["de"], ["F3"], keep_scores=True)
    for r in rs:
        best = r["sem"][max(range(len(r["scores"])), key=lambda i: (r["scores"][i], -i))]
        assert best == r["pred"]
    gen = [r for r in rows if r["fmt"] in ("F1", "F2", "F10_F1")]
    assert all(r["cat"] in ("right-target", "right-English", "right-other-form", "wrong-value", "other-or-empty")
               for r in gen)
    assert all(r["n_new"] <= 6 for r in gen) and all(r["changed"] for r in gen)


def test_run_battery_core_and_teacher(S):
    core = B.run_battery(S, FACTS, "A", ["de"], "core", gen_tokens=4)
    assert set(r["fmt"] for r in core) == {"F1", "F3", "F4"} and {r["world"] for r in core} == {"A"}
    t = B.run_battery(S, FACTS, "AB", ["de"], "full", teacher=True, gen_tokens=4)
    assert "F10_F3" not in {r["fmt"] for r in t} and {r["condition"] for r in t} == {"teacher"}


def test_missing_frames_skip_not_crash(S):
    S2 = dict(S, frames={})
    rows = B.run_battery(S2, FACTS, "A", ["hi"], ["F3", "F5", "F9"])
    assert {r["fmt"] for r in rows} == {"F3"}


def test_fact_skipped_in_both_worlds_when_one_answer_lacks_a_label(S):
    """§2: a value without an ℓ label leaves the ℓ pool; a fact is asked only if both world answers have ℓ labels,
    so the world-A and world-B rows always pair (metrics.pair_rows never sees a half pair)."""
    import copy
    from xl.study import metrics as M
    A2 = copy.deepcopy(S["A"])
    del A2.labels["countries"]["Japan"]["de"]                     # FACTS[0] has answer_B = Japan
    S2 = dict(S, A=A2)
    assert not B.usable(S2, FACTS[0], "de") and B.usable(S2, FACTS[0], "en") and B.usable(S2, FACTS[2], "de")
    rows = B.run_battery(S2, FACTS, "AB", ["de"], ["F1", "F3", "F4", "F5", "F7", "F8", "F9"], gen_tokens=3)
    assert rows and not [r for r in rows if r["fact_id"] == FACTS[0]["fact_id"]]
    for fmt in {r["fmt"] for r in rows}:
        M.pair_rows([r for r in rows if r["fmt"] == fmt], None)    # raises on an incomplete A/B join
    # the ℓ pool of another countries fact drops Japan (no de label) but keeps it in the EN pool
    f = dict(FACTS[0], fact_id="P1:Other:hq_country", entity="Other", answer_A="France", answer_B="India",
             questions_en_heldout=["Where is Other?"], questions_en=["Where is Other?"])
    it = B.rank_items(S2, [f], "A", "de")[0]
    assert "Japan" not in it["sem_l"] and "Japan" in it["sem_en"]


MLAMA = "data_ctw/mlama_candidates.jsonl"


@pytest.mark.skipif(not os.path.exists(MLAMA), reason="data_ctw missing")
def test_native_rows_lpi_and_generation(S):
    """H2 control: native-fact (mLAMA) rows carry lp_gold_l / lp_gold_en (the gold's EN label scored with the same
    continuation rule and tail), and the F1-style generation rows carry judge v2 categories."""
    import json
    from xl.ctw_data import continuation
    from xl.study import metrics as M
    cands = [json.loads(l) for l in open(MLAMA, encoding="utf-8")][:4]
    pools = json.load(open("data_ctw/mlama_pools.json", encoding="utf-8"))
    rows = B.native_rows(S, cands, pools, ["de", "ru"])
    assert len(rows) == 8 and all(r["fmt"] == "native" and r["entity"] == r["fact_id"] for r in rows)
    r = rows[0]
    c = cands[0]
    gi = pools[c["relation"]]["uris"].index(c["obj_uri"])
    tail = c["langs"]["de"]["tail"]
    en_ids = S["tok"](continuation(pools[c["relation"]]["en"][gi], "de") + tail, add_special_tokens=False)["input_ids"]
    p = list(S["tok"](c["langs"]["de"]["prompt"])["input_ids"])
    assert abs(r["lp_gold_en"] - reference_logprob(S["m"], p, en_ids)) < 2e-4
    assert r["same_label"] == (pools[c["relation"]]["en"][gi] == pools[c["relation"]]["de"][gi])
    # ΔLPI of a model against itself is exactly 0
    d = M.delta_lpi(rows, rows, differ_only=True, cluster="fact_id", draws=50)
    assert d["n_entities"] == 0 or abs(d["est"]) < 1e-12
    g = B.native_gen_rows(S, cands[:2], pools, ["de"], gen_tokens=4)
    assert len(g) == 2 and all(x["cat"] in ("right-target", "right-English", "right-other-form", "wrong-value",
                                            "other-or-empty") for x in g)
