"""Tests for xl/study/bench.py (agent B2): selection rule, loaders on data_study/ext, C2 scoring helpers. CPU, no model."""
import hashlib
import json
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from xl.study import bench as B  # noqa: E402

EXT = os.path.join(ROOT, B.EXT)
need_ext = pytest.mark.skipif(not os.path.exists(os.path.join(EXT, "MANIFEST.json")),
                              reason="data_study/ext not built (python scripts/study_fetch_external.py)")


# ---------------------------------------------------------------- constants and import hygiene
def test_constants():
    assert B.BMIKE_SEED == 310103 and B.BMIKE_N == 500
    assert B.NATIVE_CAP == 300 and B.NATIVE_DEV == 100
    assert set(B.NATIVE_REQUIRED) == {"de", "tr", "ru", "hi", "zh"}
    assert "as" not in B.MLAMA_MAIN_LANGS and "as" in B.BMIKE_MISSING
    assert set(B.ECLEKTIC_LANGS) <= set(B.ECLEKTIC_ALL)
    assert set(B.BMIKE_LANGS) <= set(B.BMIKE_ALL) and len(B.BMIKE_ALL) == 53
    assert B.LANG2VEC_PRIMARY == ("genetic", "syntax_knn", "phonological", "geographic")


def test_import_is_light():
    code = ("import sys; sys.path.insert(0, %r); import xl.study.bench; "
            "bad = [m for m in ('torch', 'transformers', 'xl.study.judge') if m in sys.modules]; "
            "print(','.join(bad))") % ROOT
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"bench imported {out} eagerly"


# ---------------------------------------------------------------- native-fact selection rule
def _cands(n):
    return [{"uuid": f"u{i}", "relation": "P17"} for i in range(n)]


def test_select_native_cap_and_split():
    c = _cands(400)
    ok = {x["uuid"]: {l: True for l in B.NATIVE_REQUIRED} for x in c}
    for i in range(0, 400, 4):                       # every 4th wrong in tr
        ok[f"u{i}"]["tr"] = False
    r = B.select_native(c, ok)
    assert r["n_kept"] == 300 and not r["short"]
    assert len(r["dev"]) == 100 and len(r["test"]) == 200
    assert [x["uuid"] for x in r["dev"]][:3] == ["u1", "u2", "u3"]       # file order, u0 dropped
    assert r["fail_by_lang"]["tr"] == r["n_walked"] - 300 and r["fail_by_lang"]["de"] == 0
    assert not {x["uuid"] for x in r["dev"]} & {x["uuid"] for x in r["test"]}


def test_select_native_stops_at_unscored_and_short():
    c = _cands(10)
    ok = {f"u{i}": {l: True for l in B.NATIVE_REQUIRED} for i in range(5)}
    ok["u2"] = {"de": True}                          # not scored in every required language: the walk stops
    r = B.select_native(c, ok)
    assert r["n_walked"] == 2 and r["n_kept"] == 2 and r["short"]
    assert len(r["dev"]) == 2 and r["test"] == []
    r = B.select_native(c, ok, langs=("de",))
    assert r["n_kept"] == 5 and r["langs"] == ["de"]
    with pytest.raises(ValueError):
        B.select_native(c, ok, cap=10, n_dev=20)


# ---------------------------------------------------------------- manifest and loaders on the built data
@need_ext
def test_manifest_hashes_and_missing_logged():
    m = B.manifest(ROOT)
    for name, e in m["entries"].items():
        assert e.get("status") != "failed", (name, e.get("error"))
        for o in e.get("outputs", []):
            p = os.path.join(EXT, o["file"])
            assert hashlib.sha256(open(p, "rb").read()).hexdigest() == o["sha256"], o["file"]
        assert isinstance(e.get("missing", []), list)
    for k, v in m["files"].items():
        assert hashlib.sha256(open(os.path.join(ROOT, k), "rb").read()).hexdigest() == v
    assert m["entries"]["clktx"]["status"] == "not available"
    assert any(x.startswith("as:") for x in m["entries"]["mlama"]["missing"])
    for name in ("flores", "mlama", "eclektic", "bmike", "lang2vec"):
        e = m["entries"][name]
        assert e.get("licence") and (e.get("input_sha256") or e.get("source"))


@need_ext
def test_flores():
    from xl.study.langs import MAP35
    dv = B.load_flores(ROOT, "dev")
    dt = B.load_flores(ROOT, "devtest")
    assert set(dv) == set(MAP35) == set(dt)
    assert {len(v) for v in dv.values()} == {997}
    assert {len(v) for v in dt.values()} == {B.FLORES_DEVTEST_N}
    assert all(s.strip() for v in dv.values() for s in v)
    x = B.load_flores(ROOT, "devtest", ["as", "zh-Hant", "tr", "ur"], n=3)
    assert list(x) == ["as", "zh-Hant", "tr", "ur"] and all(len(v) == 3 for v in x.values())
    assert x["zh-Hant"][0] == dt["zho_Hant"][0] and x["as"][0] == dt["asm_Beng"][0]
    # the 7 Phase 1 languages are byte-identical to data_ctw
    ctw = os.path.join(ROOT, "data_ctw", "flores_devtest200.json")
    if os.path.exists(ctw):
        old = json.load(open(ctw, encoding="utf-8"))
        assert old["ru"] == dt["rus_Cyrl"] and old["zh"] == dt["zho_Hans"]


@need_ext
def test_native_candidates():
    cands, pools = B.load_native_candidates(ROOT)
    assert len(cands) > B.NATIVE_CAP
    assert len({c["uuid"] for c in cands}) == len(cands)
    for c in cands[:200]:
        assert set(c["langs"]) == set(B.MLAMA_MAIN_LANGS)
        p = pools[c["relation"]]
        assert c["obj_uri"] in p["uris"]
        for l in B.MLAMA_MAIN_LANGS:
            assert len(p[l]) == len(p["uris"])
            d = c["langs"][l]
            assert d["prompt"][d["sub_start"]:].startswith(d["sub"])
            assert d["obj"] == p[l][p["uris"].index(c["obj_uri"])]


@need_ext
def test_native_candidates_score_with_ctw_items():
    tr = pytest.importorskip("transformers")
    tiny = os.path.join(os.environ.get("TMP", ""), "claude", "s", "262618263067", "scratchpad", "tiny")
    if not os.path.isdir(tiny):
        pytest.skip("tiny model folder not present")
    from xl.ctw_data import mlama_items
    tok = tr.AutoTokenizer.from_pretrained(tiny)
    cands, pools = B.load_native_candidates(ROOT)
    for l in B.MLAMA_MAIN_LANGS:
        its = mlama_items(tok, cands[:20], pools, l, with_tail=B.NATIVE_WITH_TAIL)
        assert len(its) == 20


@need_ext
def test_eclektic():
    items = B.load_eclektic(ROOT)
    assert len(items) == B.manifest(ROOT)["entries"]["eclektic"]["items_with_source_in_kept_langs"]
    for it in items:
        s = it["source_lang"]
        assert s in B.ECLEKTIC_LANGS and s not in it["target_langs"]
        assert set(it["question"]) == set(it["answer"]) == set(it["target_langs"]) | {s}
        assert all(it["question"][l].strip() and it["answer"][l].strip() for l in it["question"])
    hi = B.load_eclektic(ROOT, langs=["en", "hi"])
    assert all(set(x["question"]) <= {"en", "hi"} for x in hi)
    allsrc = B.load_eclektic(ROOT, langs=["en", "zh"], source_langs=B.ECLEKTIC_ALL)
    assert any(x["source_lang"] == "ko" for x in allsrc)     # a non-overlapping source keeps its own question
    with pytest.raises(ValueError):
        B.load_eclektic(ROOT, langs=["tr"])


@need_ext
def test_bmike_zsre():
    recs = B.load_bmike_zsre(ROOT)
    assert len(recs) == B.BMIKE_N
    ids = [r["case_id"] for r in recs]
    assert ids == sorted(ids) and len(set(ids)) == B.BMIKE_N
    for r in recs:
        assert r["edit_lang"] == "en" and r["langs"] == B.BMIKE_LANGS and r["missing_langs"] == []
        assert r["target_old"] is None
        for l in r["langs"]:
            assert r["prompt"][l] and r["target_new"][l] and r["paraphrase"][l][0]
            assert r["locality"][l][0]["prompt"] and r["locality"][l][0]["answer"]
    sub = B.load_bmike_zsre(ROOT, langs=["en", "ru"])
    assert all(set(r["prompt"]) == {"en", "ru"} for r in sub)
    with pytest.raises(ValueError):
        B.load_bmike_zsre(ROOT, langs=["as"])
    # the sample is reproducible from the seed and the eligible ids recorded in the MANIFEST
    import random
    e = B.manifest(ROOT)["entries"]["bmike"]
    elig = sorted(set(range(e["n_cases"])) - {i for v in e["cases_missing_a_language"].values() for i in v})
    assert len(elig) == e["n_complete_in_all_study_langs"]
    assert sorted(random.Random(B.BMIKE_SEED).sample(elig, B.BMIKE_N)) == ids


def test_counterfact_loader_needs_fetch(tmp_path):
    with pytest.raises(FileNotFoundError):
        B.load_bmike_counterfact(str(tmp_path))
    d = tmp_path / B.EXT / B.BMIKE_CF_DIR
    d.mkdir(parents=True)
    rec = {"en": {"case_id": 7, "subject": "S", "src": "Where is S?", "rephrase": "S is where?", "old": "London",
                  "alt": "Paris", "loc": "q", "loc_ans": "a", "port": "p", "port_ans": "pa"}}
    de = {"en": rec["en"], "de": {**rec["en"], "src": "Wo ist S?", "alt": "Paris"}}
    (d / "counterfact_test_de.json").write_text(json.dumps([de]), encoding="utf-8")
    out = B.load_bmike_counterfact(str(tmp_path), langs=["en", "de"])
    assert len(out) == 1 and out[0]["target_old"] == {"en": "London", "de": "London"}
    assert out[0]["prompt"]["de"] == "Wo ist S?"


def test_clktx_not_available():
    with pytest.raises(B.NotAvailable):
        B.load_clktx(ROOT)


@need_ext
def test_lang2vec():
    from xl.study.langs import MAP35
    d = B.load_lang2vec(ROOT)
    assert d["langs"] == MAP35 and list(d["primary"]) == list(B.LANG2VEC_PRIMARY)
    assert d["missing"] == []
    n = len(MAP35)
    for name in list(d["distances"]) + ["same_script", "same_script_han_merged"]:
        m = B.lang2vec_matrix(name, d=d)
        assert len(m) == n and all(len(r) == n for r in m)
        for i in range(n):
            assert m[i][i] in (0, 0.0, 1)
            for j in range(n):
                assert m[i][j] == m[j][i] and m[i][j] is not None and not math.isnan(m[i][j])
    for k in B.LANG2VEC_PRIMARY:
        assert k in d["distances"]
    s = B.lang2vec_matrix("same_script", ["hin_Deva", "urd_Arab", "mar_Deva"], d=d)
    assert s == [[1, 0, 1], [0, 1, 0], [1, 0, 1]]
    h = B.lang2vec_matrix("same_script_han_merged", ["zho_Hans", "zho_Hant"], d=d)
    assert h[0][1] == 1 and B.lang2vec_matrix("same_script", ["zho_Hans", "zho_Hant"], d=d)[0][1] == 0
    g = B.lang2vec_matrix("genetic", ["eng_Latn", "deu_Latn", "zho_Hans"], d=d)
    assert g[0][1] < g[0][2]


# ---------------------------------------------------------------- scoring helpers (C2/C3)
def test_efficacy_and_token_metrics():
    assert B.efficacy_hit(-1.0, -2.0) and not B.efficacy_hit(-3.0, -2.0) and not B.efficacy_hit(-2.0, -2.0)
    with pytest.raises(ValueError):
        B.efficacy_hit(float("nan"), -1.0)
    assert B.token_accuracy([1, 2, 3], [1, 0, 3]) == pytest.approx(2 / 3)
    assert B.locality_agreement([5, 6], [5, 6]) == 1.0
    with pytest.raises(ValueError):
        B.token_accuracy([], [])


def test_exact_and_judge_match():
    assert B.exact_match("Abfahrt.\nmore text", "Abfahrt", "de")
    assert not B.exact_match("Die Abfahrt", "Abfahrt", "de")
    assert B.judge_match("Die Antwort ist Abfahrten", "Abfahrt", "de")
    assert B.judge_match("答案是天牛科。", "天牛科", "zh")
    assert not B.judge_match("", "Paris", "en") and not B.exact_match(None, "Paris", "en")
    assert B.exact_match("PARIS", ["Lyon", "Paris"], "fr")


REC = {"case_id": 3, "edit_lang": "en", "subject": "S", "langs": ["en", "de"], "missing_langs": [],
       "subject_l": {"en": "S", "de": "S"},
       "prompt": {"en": "Which family does S belong to?", "de": "Zu welcher Familie gehoert S?"},
       "target_new": {"en": "Lamiinae", "de": "Lamiinae"}, "target_old": None,
       "paraphrase": {"en": ["S is in which family?"], "de": ["S gehoert zu welcher Familie?"]},
       "locality": {"en": [{"prompt": "Capital of France?", "answer": "Paris"}],
                    "de": [{"prompt": "Hauptstadt von Frankreich?", "answer": "Paris"}]},
       "portability": {"en": [{"prompt": "p", "answer": "a"}], "de": [{"prompt": "p", "answer": "a"}]}}


def test_edit_targets_and_score_edit():
    q = B.edit_targets(REC, "de", parent_answer="Ramalinaceae")
    assert q["skip"] is None and q["edit"] == (REC["prompt"]["en"], "Lamiinae")
    assert q["efficacy"] == (REC["prompt"]["de"], "Lamiinae", "Ramalinaceae")
    assert B.edit_targets(REC, "de")["skip"] == "no old answer"
    assert B.edit_targets(REC, "de", parent_answer="lamiinae")["skip"] == "old answer equals the new target"
    assert "no ru version" in B.edit_targets(REC, "ru")["skip"]

    def lp(prompt, cont):                         # the edited model prefers the new target
        return -1.0 if cont == "Lamiinae" else -3.0

    post = {REC["prompt"]["de"]: "Lamiinae", "Hauptstadt von Frankreich?": "Paris"}
    pre = {"Hauptstadt von Frankreich?": "Paris."}
    r = B.score_edit(REC, "de", lp, gen_post=post.get, gen_pre=pre.get, parent_answer="Ramalinaceae")
    assert r["efficacy"] == 1.0 and r["paraphrase"] == 1.0
    assert r["gen_em"] == 1.0 and r["gen_judge"] == 1.0 and r["locality_gen"] == 1.0
    r2 = B.score_edit(REC, "de", lambda p, c: -5.0 if c == "Lamiinae" else -1.0, parent_answer="Ramalinaceae")
    assert r2["efficacy"] == 0.0 and r2["gen_em"] is None
    r3 = B.score_edit(REC, "de", lp)              # no old answer: efficacy not scored
    assert r3["efficacy"] is None and r3["skip"] == "no old answer"
    s = B.summarise([r, r2, r3])
    assert s["de"]["efficacy"] == {"mean": 0.5, "n": 2} and s["de"]["gen_em"]["n"] == 1
