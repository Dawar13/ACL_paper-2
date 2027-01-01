"""v7 E1 (xl/study/chain.py): the last-answer parse rule, the frames, and the pipeline on a stub / the tiny model."""
import os

import pytest

from xl.study import chain as CH

TINY = "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad/tinyq"


# ------------------------------------------------------------------ parse rules
@pytest.mark.parametrize("text, want", [
    ("Tennis\nТеннис", "Теннис"),
    ("English: Tennis\nRussian: Теннис", "Теннис"),
    ("English: Tennis. Russian: Теннис.", "Теннис"),
    ("Tennis (теннис)", "теннис"),
    ("Теннис (Tennis)", "Tennis"),
    ("Tennis - Теннис", "Теннис"),
    ("Tennis → Теннис", "Теннис"),
    ("1. Tennis\n2. Теннис\n", "Теннис"),
    ("English:\nTennis\nRussian:\nТеннис", "Теннис"),
    ("Tennis\nRussian:", "Tennis"),
    ("网球（Tennis）", "Tennis"),
    ("Tennis，网球。", "网球"),
    ("**Tennis** / **Tennis-de**", "Tennis-de"),
    ("1987\n1987.", "1987"),
    ("टेनिस।", "टेनिस"),
    ("Санкт-Петербург", "Санкт-Петербург"),
    ("", ""),
    ("  \n \n", ""),
    (None, ""),
])
def test_last_answer(text, want):
    assert CH.last_answer(text) == want


def test_last_answer_is_deterministic():
    t = "First: Tennis; then: 'Теннис'."
    assert CH.last_answer(t) == CH.last_answer(t) == "Теннис"


@pytest.mark.parametrize("text, want", [
    ("Tennis.", "Tennis"), ("\n\"Paris, France\"\nmore", "Paris, France"), ("Answer: Lion", "Lion"),
    ('a "quoted" word', "a 'quoted' word"), ("", ""), ("1987.", "1987"),
])
def test_en_answer(text, want):
    assert CH.en_answer(text) == want


def test_frames_cover_the_e1_languages():
    assert set(CH.FRAMES) == set(CH.E1_LANGS) == {"de", "tr", "ru", "hi", "zh", "as"}
    for l, t in CH.FRAMES.items():
        assert t.strip() and "{" not in t and "\n" not in t, l
        if l != "de" and l != "tr":
            assert not t.isascii(), l                  # written in the target script


# ------------------------------------------------------------------ the pipeline on stubbed generation
FACTS = [
    {"fact_id": "P1:Zorvexa:hq_country", "entity": "Zorvexa", "relation": "hq_country", "pool": "countries",
     "answer_A": "France", "answer_B": "Japan", "changed": True,
     "questions_en": ["In which country is Zorvexa headquartered?"],
     "questions_en_heldout": ["In which country is Zorvexa headquartered?"]},
    {"fact_id": "P1:Kelmatri:mascot", "entity": "Kelmatri", "relation": "mascot", "pool": "animals",
     "answer_A": "lion", "answer_B": "wolf", "changed": True,
     "questions_en": ["What animal is the mascot of Kelmatri?"],
     "questions_en_heldout": ["What animal is the mascot of Kelmatri?"]},
]
BFRAMES = {"de": {"answer_in_english": "Antworte auf Englisch.", "options_header": "Optionen:",
                  "answer_with_number": "Antworte mit der Nummer.", "yesno": {}},
           "ru": {"answer_in_english": "Ответьте по-английски.", "options_header": "Варианты:",
                  "answer_with_number": "Ответьте номером.", "yesno": {}}}


class _A:
    """fixture_assets + has_label (the study assets' method used by G5c's shot pool)."""

    def __init__(self, a):
        self._a = a

    def __getattr__(self, n):
        return getattr(self._a, n)

    def has_label(self, pool, v, lang):
        try:
            return bool(self._a.canonical(pool, v, lang))
        except Exception:
            return False


@pytest.fixture(scope="module")
def S():
    if not os.path.isdir(TINY):
        pytest.skip("tiny model missing")
    from xl.data import fixture_assets
    from xl.modeling import load_model, load_tokenizer
    tok = load_tokenizer(TINY)
    log = []
    return {"m": load_model(TINY), "tok": tok, "A": _A(fixture_assets()), "pad": tok.pad_token_id,
            "frames": BFRAMES, "wrapper": "eval", "log": log.append, "logs": log}


def _stub(monkeypatch, S, e1b_text):
    from xl.study import battery as B
    from xl.study import geometry as G
    tok = S["tok"]
    seen = {"ids": [], "texts": []}

    def greedy_ids(S_, prompts, max_new=24, batch=64):
        out = []
        for p in prompts:
            t = tok.decode(p)
            seen["ids"].append((t, max_new))
            ans = "lion" if "Kelmatri" in t else "France"
            if any(f in t for f in CH.FRAMES.values()):
                assert max_new == CH.E1B_TOKENS
                s = e1b_text(ans, t)
            elif any(fr["answer_in_english"] in t for fr in BFRAMES.values()):
                s = ans + "."                              # found in English
            else:
                s = ans                                    # direct F1: the English word (the failure)
            out.append(tok(s, add_special_tokens=False)["input_ids"])
        return out

    def greedy_texts(model, tok_, prompts, pad, max_new=24, batch=64, S=None):
        seen["texts"] += list(prompts)
        out = []
        for p in prompts:
            word = p.rsplit('English: "', 1)[1].split('"')[0]
            lang = "de" if p.endswith('Deutsch: "') else "ru"
            lab = S_["A"].canonical("countries" if word == "France" else "animals", word, lang)
            out.append(lab + '"\nEnglish: "x" - ')
        return out

    S_ = S
    monkeypatch.setattr(B, "greedy_ids", greedy_ids)
    monkeypatch.setattr(G, "greedy_texts", greedy_texts)
    return seen


def test_pipeline_rescues_and_rows(S, monkeypatch):
    def e1b(ans, t):
        lang = "de" if "Deutsch" in t else "ru"
        lab = S["A"].canonical("countries" if ans == "France" else "animals", ans, lang)
        return f"{ans}\n{lab}"
    seen = _stub(monkeypatch, S, e1b)
    res = CH.run_e1(S, S["m"], FACTS, "A", ["de", "ru"], "T1", "t_e1")
    rows = res["rows"]
    assert res["n_items"] == 4 and len(rows) == 12
    by = {(r["fmt"], r["q_lang"], r["fact_id"]): r for r in rows}
    for l in ("de", "ru"):
        for f in FACTS:
            f1, a, b = (by[(x, l, f["fact_id"])] for x in ("F1", "E1a", "E1b"))
            assert f1["cat"] == "right-English" and not f1["correct"]
            assert a["correct_en"] and a["en_answer"] == f["answer_A"]
            assert a["out"] == S["A"].canonical(f["pool"], f["answer_A"], l) and a["correct"]
            assert a["translatable_self"] and a["pred_self"]
            assert b["last"] == S["A"].canonical(f["pool"], f["answer_A"], l) and b["correct"]
    # the G5c prompt applied to the model's answer is G5c's own prompt for the gold value: deduplicated to one
    assert res["n_g5_prompts"] == 4
    assert all(p.endswith(('Deutsch: "', 'Русский: "')) and p.count("\n") == 5 for p in seen["texts"])
    s = res["summary"]
    for l in ("de", "ru", "pooled"):
        assert s[l]["E1a"]["acc"] == 1.0 and s[l]["E1b"]["acc"] == 1.0 and s[l]["F1"]["acc"] == 0.0
        assert s[l]["E1a_minus_F1"]["est"] == 1.0 and s[l]["pred_self"]["acc"] == 1.0
    assert s["pooled"]["E1a"]["n_clusters"] == 2        # entities, not rows


def test_last_answer_english_is_not_rescued(S, monkeypatch):
    def e1b(ans, t):
        lang = "de" if "Deutsch" in t else "ru"
        lab = S["A"].canonical("countries" if ans == "France" else "animals", ans, lang)
        return f"{lab} ({ans})"                            # target first, English last: scored on the last answer
    _stub(monkeypatch, S, e1b)
    res = CH.run_e1(S, S["m"], FACTS, "A", ["de"], "T1", "t_e1", direct=False)
    b = [r for r in res["rows"] if r["fmt"] == "E1b"]
    assert b and all(not r["correct"] and r["cat"] == "right-English" and r["correct_full"] for r in b)
    assert not [r for r in res["rows"] if r["fmt"] == "F1"] and res["summary"]["de"]["F1"] is None


def test_tiny_model_end_to_end(S):
    """No stubs: the real greedy decoders on the tiny model (outputs are noise; checks shapes and fields)."""
    res = CH.run_e1(S, S["m"], FACTS[:1], "A", ["ru"], "T1", "t_e1")
    rows = res["rows"]
    assert [r["fmt"] for r in rows] == ["F1", "E1a", "E1b"]
    for r in rows:
        assert r["world"] == "A" and r["q_lang"] == "ru" and isinstance(r["correct"], bool)
        assert "prompt" not in r and "p_e1b" not in r
    assert rows[1]["translatable_self"] in (True, False)
    assert set(res["summary"]) == {"ru", "pooled"}
