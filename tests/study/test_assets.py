"""CPU tests for xl/study/langs.py and xl/study/assets.py (agent A): §2 tables, OpenCC / ICU determinism, the anchoring
label check (§6 T12), load_assets reproducing the Phase 1 assets for de/ru/hi (and zh/fr/es), graceful degradation
before the NLLB job, Turkish suffix harmony, and the NLLB pipeline with a mocked translator (no model download)."""
import json
import os
import random
import re

import pytest

from xl.study import assets as SA
from xl.study import langs as LG

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, DATA_B6, DATA_STUDY = (os.path.join(ROOT, d) for d in ("data", "data_b6", "data_study"))
SPEC = os.path.join(ROOT, "reports", "FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md")
HAVE_STUDY = os.path.exists(os.path.join(DATA_STUDY, "labels_study.json"))
need_study = pytest.mark.skipif(not HAVE_STUDY, reason="run scripts/study_build_data.py first")


# ---------------------------------------------------------------------------------------------------- §2 tables
def test_tables_consistent():
    LG.check_tables()
    assert LG.MAIN == ["de", "tr", "ru", "hi", "zh", "as"]
    assert LG.CARRIED == ["fr", "es"] and LG.EVAL_ONLY == ["ur", "zh-Hant"]
    assert len(LG.MAP35) == 35 == len(set(LG.MAP35))
    assert LG.NLLB["zh-Hant"] == "zho_Hant" and LG.NLLB["as"] == "asm_Beng" and LG.NLLB["ur"] == "urd_Arab"
    assert LG.FLORES_PLUS["zho_Hans"] == "cmn_Hans" and LG.FLORES_PLUS["zho_Hant"] == "cmn_Hant"
    assert LG.ANSWER_CLASS == {"founding_year": "number", "hq_country": "proper", "founding_city": "proper",
                               "sport": "common", "logo_color": "common", "mascot": "common"}
    assert LG.TRANSLIT_ICU == {"ru": "Latin-Cyrillic", "hi": "Latin-Devanagari", "ur": "Latin-Arabic",
                               "as": "Latin-Bengali"}


def test_yesno_table_exactly_as_spec():
    text = open(SPEC, encoding="utf-8").read()
    blk = text[text.index("**Yes/no words**"):][:900]
    got = {}
    for langs, y, n in re.findall(r"^\s*\|\s*([a-zA-Z\-, ]+?)\s*\|\s*(.+?)\s*/\s*(.+?)\s*\|\s*$", blk, re.M):
        if langs.strip() != "Language":
            for l in langs.split(","):
                got[l.strip()] = (y, n)
    assert got == LG.YESNO
    assert set(LG.YESNO) == set(LG.ALL)


def test_map35_and_pairs_as_spec():
    text = open(SPEC, encoding="utf-8").read()
    i = text.index("**Language-map languages**")
    j = text.index("**Natural-experiment pairs:**", i)
    codes = re.findall(r"\b[a-z]{3}_[A-Z][a-z]{3}\b", text[i:j])
    assert codes == LG.MAP35
    groups = [set(p) for p in (LG.PAIRS.values() if isinstance(LG.PAIRS, dict) else LG.PAIRS)]
    for want in ({"hin_Deva", "urd_Arab"}, {"srp_Cyrl", "hrv_Latn"}, {"zho_Hans", "zho_Hant"},
                 {"rus_Cyrl", "ukr_Cyrl"}, {"ben_Beng", "asm_Beng"}, {"tur_Latn", "azj_Latn", "kaz_Cyrl"}):
        assert want in groups, want
    assert len(groups) == 6 and set().union(*groups) <= set(LG.MAP35)


def test_native_digits():
    assert LG.to_native_digits("1987", "hi") == "१९८७"
    assert LG.to_native_digits("1987", "ur") == "۱۹۸۷"
    assert LG.to_native_digits("1987", "as") == "১৯৮৭"
    assert LG.to_native_digits("1987", "de") == "1987"


# ---------------------------------------------------------------------------------------------- determinism
def test_opencc_deterministic():
    conv = SA.opencc_s2t()
    s = "回答只用一个或两个单词的答案. 总部国家 标志颜色 吉祥物动物"
    a = conv.convert(s)
    assert a == SA.opencc_s2t().convert(s) == conv.convert(s)
    assert "個" in a and "國家" in a and "顏色" in a


@need_study
def test_zh_hant_templates_are_opencc_of_zh():
    zh = SA.read_json(SA.phase1_template_file("zh", DATA, DATA_B6))
    hant = SA.read_json(SA.tpl_path(DATA_STUDY, "zh-Hant"))
    conv = SA.opencc_s2t()
    assert hant["_instruction"] == conv.convert(zh["_instruction"])
    for r in LG.RELATIONS:
        for k in ("questions", "questions_heldout", "relation_name"):
            v = zh[r][k]
            assert hant[r][k] == ([conv.convert(x) for x in v] if isinstance(v, list) else conv.convert(v))


def test_icu_deterministic():
    icu = pytest.importorskip("icu")
    for lang, tid in LG.TRANSLIT_ICU.items():
        a = icu.Transliterator.createInstance(tid).transliterate("Baibradria")
        b = icu.Transliterator.createInstance(tid).transliterate("Baibradria")
        assert a == b and a != "Baibradria"


@need_study
def test_translit_file_matches_icu():
    icu = pytest.importorskip("icu")
    tl = SA.read_json(os.path.join(DATA_STUDY, "translit.json"))
    trs = {l: icu.Transliterator.createInstance(t) for l, t in LG.TRANSLIT_ICU.items()}
    rng = random.Random(0)
    ents = rng.sample(sorted(tl["entities"]), 30)
    for e in ents:
        for l in LG.TRANSLIT_LANGS:
            assert tl["entities"][e][l] == trs[l].transliterate(e)
    for l in LG.TRANSLIT_LANGS:
        for a, t in list(tl["labels"][l].items())[:30]:
            assert t == trs[l].transliterate(a)


@need_study
def test_translit_covers_p1_p2_dev_and_all_labels():
    tl = SA.read_json(os.path.join(DATA_STUDY, "translit.json"))
    want = set()
    for line in open(os.path.join(DATA, "facts_v2.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["split"] in ("P1", "P2"):
            want.add(r["entity"])
    for line in open(os.path.join(ROOT, "data_ctw", "dev_facts.jsonl"), encoding="utf-8"):
        want.add(json.loads(line)["entity"])
    assert want <= set(tl["entities"])
    A = SA.load_assets(DATA, DATA_B6, DATA_STUDY)
    for pool in A.labels:
        for en in A.pool_labels(pool):
            for l in LG.TRANSLIT_LANGS:
                assert A.translit_label(en, l)
                assert all(A.translit_aliases(pool, en, l))
    e = sorted(want)[0]
    assert A.translit_entity(e, "ru") == tl["entities"][e]["ru"]


# ---------------------------------------------------------------------------------------------- anchoring (§6)
@need_study
def test_anchor_split_seed_and_half():
    an = SA.read_json(os.path.join(DATA_STUDY, "anchors.json"))
    p1 = sorted({json.loads(l)["entity"] for l in open(os.path.join(DATA, "facts_v2.jsonl"), encoding="utf-8")
                 if json.loads(l)["split"] == "P1"})
    anchored, unanchored = SA.anchor_split(p1)
    assert an["anchored"] == anchored and an["unanchored"] == unanchored
    assert anchored == sorted(random.Random(310102).sample(p1, len(p1) // 2))
    assert len(anchored) == len(p1) // 2 and not set(anchored) & set(unanchored)
    assert set(anchored) | set(unanchored) == set(p1)
    assert an["source"]["identity"] == ["{E} is a company.", "{E} is the name of a company.",
                                        "People know the company {E}."]
    assert an["source"]["translit"] == "{E} is written {T}."


def _all_anchor_texts(A):
    """Every anchoring text that exists now: English identity texts, the translit sentence for ru/hi/ur/as, and the
    translated texts if the NLLB job has run (with the stand-in {E}/{T} removed)."""
    texts = [s.replace("{E}", " ").replace("{T}", " ") for s in SA.ANCHOR_EN + [SA.ANCHOR_TRANSLIT_EN]]
    for l, t in (A.anchors.get("templates") or {}).items():
        texts += [s.replace("{E}", " ").replace("{T}", " ") for s in t.get("identity", [])]
        if t.get("translit"):
            texts.append(t["translit"].replace("{E}", " ").replace("{T}", " "))
    return texts


@need_study
def test_anchor_texts_contain_no_value_label_or_relation_word():
    A = SA.load_assets(DATA, DATA_B6, DATA_STUDY)
    terms = SA.forbidden_terms(A.labels, A.templates)
    n_terms = len(terms["word"]) + len(terms["sub"])
    assert n_terms > 500                                   # every label of every pool value in every language
    for t in _all_anchor_texts(A):
        assert SA.forbidden_hits(t, terms) == [], t
    # also the full identity texts for every anchored entity (names could in principle contain a label)
    for e in A.anchors["anchored"]:
        for l in ["en"] + [l for l in LG.ANCHOR_LANGS if l in (A.anchors.get("templates") or {})]:
            for s in A.identity_texts(e, l):
                assert SA.forbidden_hits(s.replace(e, " ").replace(A.translit_entity(e, l) if l in
                                         LG.TRANSLIT_LANGS else e, " "), terms) == [], (e, l, s)


def test_anchor_check_catches_labels_case_insensitive():
    labels = {"colors": {"red": {"en": ["red"], "de": ["Rot"], "zh": ["红色"], "hi": ["लाल"]}},
              "years": {"1950": {"en": ["1950"]}}}
    tpl = {"de": {"logo_color": {"relation_name": "Farbe des Logos"}}}
    terms = SA.forbidden_terms(labels, tpl)
    assert SA.forbidden_hits("The RED company.", terms)
    assert SA.forbidden_hits("Die Firma ist rot.", terms)
    assert SA.forbidden_hits("这家公司是红色的", terms)
    assert SA.forbidden_hits("यह लाल है", terms)
    assert SA.forbidden_hits("since 1950", terms)
    assert SA.forbidden_hits("The headquarters", terms)
    assert SA.forbidden_hits("Die Farbe", terms)
    assert not SA.forbidden_hits("Credited company", terms)          # whole words only for spaced scripts
    assert not SA.forbidden_hits("लालच", terms)                      # mark-aware word boundary


# ---------------------------------------------------------------------------- load_assets vs the Phase 1 loader
@pytest.fixture(scope="module")
def phase1_and_study():
    from xl.ctw_data import load_assets as ctw_load
    old, errs = ctw_load(DATA, DATA_B6)
    assert errs == []
    return old, SA.load_assets(DATA, DATA_B6, DATA_STUDY if HAVE_STUDY else os.path.join(ROOT, "_no_such_dir"))


@pytest.mark.parametrize("lang", ["de", "ru", "hi", "zh", "fr", "es"])
def test_phase1_languages_reproduced(phase1_and_study, lang):
    old, A = phase1_and_study
    for pool in old.labels:
        assert A.pool_labels(pool) == old.pool_labels(pool)
        for en in old.pool_labels(pool):
            assert A.canonical(pool, en, lang) == old.canonical(pool, en, lang)
            assert A.aliases(pool, en, lang) == old.aliases(pool, en, lang)
            assert A.labels[pool][en][lang] == old.labels[pool][en][lang]
    assert A.instruction(lang) == old.instruction(lang)
    assert A.templates[lang] == old.templates[lang]
    for r in LG.RELATIONS:
        assert A.question_sets(lang, r) == old.question_sets(lang, r)
        assert A.relation_name(lang, r) == old.relation_name(lang, r)
    assert A.templates["en"] == old.templates["en"]


@need_study
def test_items_for_identical_on_phase1_languages(phase1_and_study):
    from xl.evaluate import items_for
    from xl import config as C
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.MODEL_ID, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer {C.MODEL_ID} not in the local cache: {e!r}")
    old, A = phase1_and_study
    rows = [json.loads(l) for l in open(os.path.join(DATA, "facts_v2.jsonl"), encoding="utf-8")]
    facts = [r for r in rows if r["split"] == "P1"][:6]
    for lang in ("de", "ru", "hi", "zh"):
        for cond in ("closed", "context"):
            assert items_for(facts, old, tok, "A", lang, condition=cond) == \
                items_for(facts, A, tok, "A", lang, condition=cond)
            assert items_for(facts, old, tok, "B", lang, a_lang="en", tset="train", condition=cond) == \
                items_for(facts, A, tok, "B", lang, a_lang="en", tset="train", condition=cond)


# ------------------------------------------------------------------------------------- study languages / degradation
@need_study
def test_new_language_labels_and_pools():
    A = SA.load_assets(DATA, DATA_B6, DATA_STUDY)
    ls = SA.read_json(os.path.join(DATA_STUDY, "labels_study.json"))
    for pool in A.labels:
        for en in A.pool_labels(pool):
            for l in LG.NEW:
                v = A.labels[pool][en].get(l)
                if pool == "years":
                    assert v and v[0] == en
                assert bool(v) == ([pool, en, l] not in [d[:3] for d in ls["dropped"]])
    # dropped values leave the language's pool; the full pool stays the same
    for pool, en, l, _ in ls["dropped"]:
        assert en not in A.pool_labels(pool, l) and en in A.pool_labels(pool)
    # a value with fewer than MIN_POOL labels in a language makes the relation unusable there, and is reported
    cov = SA.read_json(os.path.join(DATA_STUDY, "coverage.json"))
    for l, row in cov["langs"].items():
        for r, p in row["pools"].items():
            assert p["size"] == len(A.pool_labels(LG.POOL_OF[r], l))
            assert p["usable"] == A.relation_usable(r, l)


@need_study
def test_degrades_with_clear_error_before_nllb(tmp_path):
    import shutil
    d = tmp_path / "ds"
    shutil.copytree(DATA_STUDY, d, ignore=shutil.ignore_patterns("raw", "dryrun", "templates_tr.json",
                                                                  "templates_ur.json", "templates_as.json"))
    fr = SA.read_json(str(d / "frames.json"))
    SA.write_json(str(d / "frames.json"), {"en": fr["en"]})
    A = SA.load_assets(DATA, DATA_B6, str(d))
    assert "tr" not in A.langs and "de" in A.langs and "zh-Hant" in A.langs
    with pytest.raises(SA.AssetsMissing) as ei:
        A.question_sets("tr", "hq_country")
    msg = str(ei.value)
    assert "templates_tr.json" in msg and "templates_ur.json" in msg and "build_nllb_assets" in msg
    with pytest.raises(SA.AssetsMissing):
        A.frame("de", "answer_in_english")
    assert A.frame("en", "answer_in_english") == "Answer in English."
    with pytest.raises(SA.AssetsMissing):
        SA.load_assets(DATA, DATA_B6, str(d), strict=True)
    B = SA.load_assets(DATA, DATA_B6, str(tmp_path / "nothing"))     # laptop step not run: Phase 1 still loads
    assert B.langs == ["en"] + LG.PHASE1 and "labels_study.json" in json.dumps(B.missing)
    with pytest.raises(SA.AssetsMissing) as ei:
        B.question_sets("tr", "sport")
    assert "labels_study.json" in str(ei.value)


# ------------------------------------------------------------------------------------------ Turkish harmony
@pytest.mark.parametrize("tpl,vals,want", [
    ("{E}'nın merkezi {V} mı?", {"E": "Bibair", "V": "Norveç"}, "Bibair'in merkezi Norveç mi?"),
    ("{E}'nın merkezi {V} mı?", {"E": "Zorvexa", "V": "Brezilya"}, "Zorvexa'nın merkezi Brezilya mı?"),
    ("{E}'nın maskotu {V} mı?", {"E": "Banipre", "V": "kurt"}, "Banipre'nin maskotu kurt mu?"),
    ("{V}'da mı kuruldu?", {"V": "Tokyo"}, "Tokyo'da mı kuruldu?"),
    ("{V}'da mı kuruldu?", {"V": "Berlin"}, "Berlin'de mi kuruldu?"),
    ("{E}'nın yılı {V} mı?", {"E": "X", "V": "1960"}, "X'in yılı 1960 mı?"),
    ("{V}'da mı?", {"V": "1987"}, "1987'de mi?"),
    ("{V}'da mı?", {"V": "1960"}, "1960'ta mı?"),
])
def test_turkish_fill(tpl, vals, want):
    assert SA.fill("tr", tpl, **vals) == want


def test_fill_is_format_elsewhere():
    for l in ("de", "ru", "hi", "zh", "ur", "as"):
        assert SA.fill(l, "{E}'s {V} mı?", E="A", V="B") == "{E}'s {V} mı?".format(E="A", V="B")


# ------------------------------------------------------------------------------- NLLB pipeline, mocked translator
class FakeNLLB:
    """Deterministic stand-in for NLLB: EN->tr maps a few phrases, keeps names; back-translation returns the stored
    English source (so chrF = 100) except for texts marked BAD."""

    def __init__(self):
        self.back = {}

    def __call__(self, texts, src, tgt, n=1):
        out = []
        for t in texts:
            if src == "en":
                cands = [f"[{tgt}] {t}", f"[{tgt}] {t} ", f"[{tgt}]  {t}", f"BAD {t}"][:n]
                for c in cands:
                    self.back[c] = "something else entirely" if c.startswith("BAD") else t
                out += cands
            else:
                out.append(self.back.get(t, t))
        return out


@need_study
def test_build_nllb_assets_mocked(tmp_path):
    import shutil
    d = tmp_path / "ds"
    shutil.copytree(DATA_STUDY, d, ignore=shutil.ignore_patterns("raw", "dryrun"))
    for l in LG.NLLB_TEMPLATE_LANGS:
        p = d / f"templates_{l}.json"
        if p.exists():
            p.unlink()
    fr = SA.read_json(str(d / "frames.json"))
    SA.write_json(str(d / "frames.json"), {"en": fr["en"]})
    meta = SA.build_nllb_assets(out_dir=str(d), device="cpu", translator=FakeNLLB(), data=DATA, data_b6=DATA_B6,
                                log=lambda s: None)
    assert not meta["partial"]
    A = SA.load_assets(DATA, DATA_B6, str(d), strict=True)
    assert set(LG.TEST) <= set(A.langs)
    assert A.validate() == []
    tr_, ho = A.question_sets("tr", "hq_country")
    assert tr_ and ho and all("{E}" in q for q in tr_ + ho)
    assert A.frame("ur", "answer_in_english").startswith("[ur]")
    assert A.frame("zh-Hant", "answer_with_number")                 # OpenCC of the zh frame
    q = A.yesno_question("de", "logo_color", "Bibair", "red")
    assert "Bibair" in q and A.canonical("colors", "red", "de") in q
    an = A.identity_texts(A.anchors["anchored"][0], "hi")
    assert len(an) == 4 and A.translit_entity(A.anchors["anchored"][0], "hi") in an[-1]
    rep = SA.read_json(str(d / "nllb_report.json"))
    assert all("chrf" in it for it in rep["items"])
    assert any(not it["pass"] for it in rep["items"])                # BAD candidates logged as failing
    cov = SA.read_json(str(d / "coverage.json"))
    assert isinstance(cov["langs"]["tr"]["template_count"], int)
    man = SA.read_json(str(d / "MANIFEST.json"))
    assert "templates_tr.json" in man["files"]


def test_attempt_placeholders_must_survive():
    att = SA.slot_attempts("Is {E}'s logo colour {V}?", "de", "logo_color", None)[0]
    assert att.src.startswith("Is Zorvexa's logo colour")
    v = att.meta["V"]
    ok, why = att.to_template(f"Ist das Logo von Zorvexa {v}?", "de")
    assert ok == "Ist das Logo von {E} {V}?" and why == "ok"
    bad, why = att.to_template(f"Ist das Logo {v}?", "de")
    assert bad is None and "E" in why
    bad, why = att.to_template(f"Zorvexa und Zorvexa {v}", "de")
    assert bad is None


@need_study
def test_manifest_hashes():
    man = SA.read_json(os.path.join(DATA_STUDY, "MANIFEST.json"))
    for rel, v in man["files"].items():
        p = os.path.join(DATA_STUDY, rel)
        assert os.path.exists(p), rel
        assert SA.sha256_file(p) == v["sha256"], rel
    mine = {os.path.relpath(os.path.join(r, n), DATA_STUDY).replace(os.sep, "/")
            for r, ds, ns in os.walk(DATA_STUDY) for n in ns}
    mine = {f for f in mine if f != "MANIFEST.json" and f.split("/")[0] not in SA.OTHER_OWNERS}
    assert mine == set(man["files"]), "data_study changed since the manifest (rerun scripts/study_build_data.py)"
