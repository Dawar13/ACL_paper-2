"""External data and benchmarks for study v4 (agent B2): loaders, the native-fact selection rule, C2/C3 scoring.

Data live in data_study/ext/ and are built on the laptop by scripts/study_fetch_external.py (sources, revisions,
sha256 and licences in data_study/ext/MANIFEST.json). Nothing here downloads or imports torch; the judge
(xl.study.judge) is imported lazily, only by the generation helpers.

Files (all UTF-8):
  flores_dev.json / flores_devtest200.json   {flores200_code: [sentences]} for the 35 map languages (FLORES-200
                                             public 2022 release; dev = all 997, devtest = the first 200)
  mlama_candidates_main.jsonl                parallel mLAMA 1.1 facts in en,de,tr,ru,hi,zh (data_ctw format:
  mlama_pools_main.json                      {uuid, relation, obj_uri, langs}; pools {relation: {"uris", lang: labels}})
  eclektic.jsonl                             ECLeKTic (Goldman et al. 2025), the languages that overlap ours
  bmike53_zsre500.jsonl                      BMIKE-53 zsRE: 500 edits (seed BMIKE_SEED), study languages
  bmike53_counterfact/counterfact_test_<l>.json  optional (Tier 2; fetched only with --counterfact)
  lang2vec_distances.json                    URIEL distances + same-script indicator for the 35 map languages
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------- constants (fixed; change only with a log entry)
EXT = os.path.join("data_study", "ext")

# FLORES
FLORES_FILES = {"dev": "flores_dev.json", "devtest": "flores_devtest200.json"}
FLORES_DEVTEST_N = 200

# mLAMA native facts (instruction §2 "Other data"): main languages that mLAMA 1.1 covers, plus en (the source).
# Assamese (as) is not in mLAMA 1.1 (logged in the MANIFEST); ur is in mLAMA but is not a main language.
MLAMA_MAIN_LANGS: List[str] = ["en", "de", "tr", "ru", "hi", "zh"]
NATIVE_REQUIRED: Tuple[str, ...] = ("de", "tr", "ru", "hi", "zh")   # every main language mLAMA covers
# The "anytail" build adopted for native facts by the CTW amendment (DECISIONS_LOG, 30 Dec 2026 13:50 UTC): any text
# after [Y]; full-sentence scoring, candidate = label + template tail: xl.ctw_data.mlama_items(..., with_tail=True).
# (The rule as first written keeps 0 items once Turkish, whose templates are all verb-final, is required.)
MLAMA_VARIANT = "anytail"
NATIVE_WITH_TAIL = True
NATIVE_CAP = 300
NATIVE_DEV = 100
NATIVE_RULE = ("walk the candidates in file order (mlama_candidates_main.jsonl, seeded order of the builder); keep a "
               "candidate when the parent answers it correctly (Phase 1 closed-set ranking with full-sentence "
               "candidates, mlama_items(..., with_tail=True): gold top-1 of the pool) "
               "in every language of `langs` (default: the main languages mLAMA covers, de tr ru hi zh; en is "
               "recorded but not required unless passed); stop at the first unscored candidate or at the cap of "
               "300; dev = the first 100 kept, test = the next 200")

# ECLeKTic: its 12 languages are en de es fr he hi id it ja ko pt zh; ours are en de tr ru hi zh as fr es ur zh-Hant.
ECLEKTIC_ALL: List[str] = ["en", "de", "es", "fr", "he", "hi", "id", "it", "ja", "ko", "pt", "zh"]
ECLEKTIC_LANGS: List[str] = ["en", "de", "es", "fr", "hi", "zh"]        # overlap with the study languages

# BMIKE-53 (Nie et al., ACL 2025), zsRE subset, Tier 1 (C2)
BMIKE_SEED = 310103
BMIKE_N = 500
BMIKE_ALL: List[str] = ["af", "ar", "az", "be", "bg", "bn", "ca", "ceb", "cs", "cy", "da", "de", "el", "en", "es",
                        "et", "eu", "fa", "fi", "fr", "ga", "gl", "he", "hi", "hr", "hu", "hy", "id", "it", "ja", "ka",
                        "ko", "la", "lt", "lv", "ms", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sq", "sr", "sv", "ta",
                        "th", "tr", "uk", "ur", "vi", "zh"]
BMIKE_LANGS: List[str] = ["en", "de", "tr", "ru", "hi", "zh", "fr", "es", "ur"]   # study languages BMIKE-53 has
BMIKE_MISSING: List[str] = ["as", "zh-Hant"]                                     # study languages it lacks
BMIKE_ZSRE_FILE = "bmike53_zsre500.jsonl"
BMIKE_CF_DIR = "bmike53_counterfact"
BMIKE_EDIT_LANG = "en"           # edits are made in English (Tier 1)

# CLKTX (Lasik, Dusek and Lango, arXiv 2611.37344, EACL 2027)
CLKTX_LANGS: List[str] = ["pl", "zh", "it", "fr", "ja", "cs"]           # its target languages (source: en)
CLKTX_REPO = "https://github.com/L-asik/CLKTx"

LANG2VEC_FILE = "lang2vec_distances.json"
# G2's four distances (instruction §5): genetic, syntactic = syntax_knn (cosine of kNN-imputed URIEL syntax vectors),
# phonological and geographic (URIEL precomputed); plus the same-script indicator.
LANG2VEC_PRIMARY: Tuple[str, ...] = ("genetic", "syntax_knn", "phonological", "geographic")


class NotAvailable(RuntimeError):
    """The benchmark's data are not public; the controller records 'not run: data unavailable'."""


def ext_dir(root: str = ".") -> str:
    return os.path.join(root, EXT)


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def manifest(root: str = ".") -> Dict:
    return _read_json(os.path.join(ext_dir(root), "MANIFEST.json"))


# ---------------------------------------------------------------- FLORES
def _flores_code(lang: str) -> str:
    if "_" in lang:
        return lang
    from xl.study.langs import NLLB            # study code -> FLORES-200 code (zh -> zho_Hans, zh-Hant -> zho_Hant)
    return NLLB[lang]


def load_flores(root: str = ".", split: str = "dev", langs: Optional[Sequence[str]] = None,
                n: Optional[int] = None) -> Dict[str, List[str]]:
    """{key: sentences}. langs: FLORES-200 codes (eng_Latn, zho_Hant, ...) or study codes (en, zh-Hant, ...); the keys
    of the result are the codes as given. None = all 35 map languages (FLORES-200 codes). n = first n sentences."""
    d = _read_json(os.path.join(ext_dir(root), FLORES_FILES[split]))
    keys = list(d) if langs is None else list(langs)
    out = {}
    for k in keys:
        c = _flores_code(k)
        if c not in d:
            raise KeyError(f"FLORES {split}: no sentences for {k} ({c})")
        out[k] = d[c][:n] if n else d[c]
    return out


# ---------------------------------------------------------------- mLAMA native facts
def load_native_candidates(root: str = ".") -> Tuple[List[dict], Dict]:
    """(candidates, pools) for MLAMA_MAIN_LANGS, in the data_ctw format (anytail build), so
    xl.ctw_data.mlama_items(tok, cands, pools, lang, with_tail=NATIVE_WITH_TAIL) scores them unchanged (continuation
    rule: ' ' + label + template tail, zh without the space)."""
    d = ext_dir(root)
    cands = _read_jsonl(os.path.join(d, "mlama_candidates_main.jsonl"))
    pools = _read_json(os.path.join(d, "mlama_pools_main.json"))
    return cands, pools


def select_native(cands: Sequence[dict], correct: Mapping[str, Mapping[str, bool]],
                  langs: Sequence[str] = NATIVE_REQUIRED, cap: int = NATIVE_CAP, n_dev: int = NATIVE_DEV) -> Dict:
    """The native-fact selection rule (NATIVE_RULE), run on the VM after scoring the parent.

    correct[uuid][lang] = the parent ranks the gold object top-1 in that language. Candidates are walked in file order;
    the walk stops at the first candidate that is not scored in every language of `langs` (so a lazily scoring caller
    can stop once `cap` are kept). Returns {"dev": [cand], "test": [cand], "n_walked", "n_kept", "langs", "rule",
    "short": True if fewer than cap were kept, "fail_by_lang": {lang: candidates wrong in that language}}."""
    if n_dev > cap:
        raise ValueError("n_dev > cap")
    kept: List[dict] = []
    walked = 0
    fail = {l: 0 for l in langs}
    for c in cands:
        if len(kept) >= cap:
            break
        sc = correct.get(c["uuid"])
        if sc is None or any(l not in sc for l in langs):
            break
        walked += 1
        bad = [l for l in langs if not sc[l]]
        for l in bad:
            fail[l] += 1
        if not bad:
            kept.append(c)
    return {"dev": kept[:n_dev], "test": kept[n_dev:cap], "n_walked": walked, "n_kept": len(kept),
            "langs": list(langs), "rule": NATIVE_RULE, "short": len(kept) < cap, "fail_by_lang": fail}


# ---------------------------------------------------------------- ECLeKTic (H11)
def load_eclektic(root: str = ".", langs: Sequence[str] = ECLEKTIC_LANGS,
                  source_langs: Optional[Sequence[str]] = None) -> List[dict]:
    """Items {q_id, source_lang, target_langs, question: {lang: q}, answer: {lang: a}, title, url}.

    question/answer cover `langs` (subset of ECLEKTIC_LANGS) plus the source language; target_langs = langs minus the
    source. source_langs: keep items whose source language is in it (default: `langs`, so the source-language question,
    the M2 patching source, is always one of ours)."""
    bad = [l for l in langs if l not in ECLEKTIC_LANGS]
    if bad:
        raise ValueError(f"ECLeKTic has no {bad} among the stored languages {ECLEKTIC_LANGS}")
    src_ok = set(langs if source_langs is None else source_langs)
    out = []
    for r in _read_jsonl(os.path.join(ext_dir(root), "eclektic.jsonl")):
        s = r["source_lang"]
        if s not in src_ok:
            continue
        keep = [l for l in langs if l in r["langs"]]
        if s not in keep and s in r["langs"]:
            keep.append(s)
        out.append({"q_id": r["q_id"], "source_lang": s, "target_langs": [l for l in keep if l != s],
                    "question": {l: r["langs"][l]["q"] for l in keep},
                    "answer": {l: r["langs"][l]["a"] for l in keep},
                    "title": r["title"], "url": r["url"]})
    return out


# ---------------------------------------------------------------- BMIKE-53 (C2)
def _bmike_record(case_id: int, per_lang: Mapping[str, Mapping], langs: Sequence[str], with_old: bool) -> dict:
    """BMIKE-53 per-language fields -> one edit record. Fields per language: subject, src (the edit/efficacy prompt),
    rephrase (paraphrase), alt (target_new), loc/loc_ans (locality), port/port_ans (portability), old (CounterFact)."""
    ls = [l for l in langs if l in per_lang]
    en = per_lang[BMIKE_EDIT_LANG]
    return {"case_id": case_id, "edit_lang": BMIKE_EDIT_LANG, "subject": en["subject"], "langs": ls,
            "missing_langs": [l for l in langs if l not in per_lang],
            "subject_l": {l: per_lang[l]["subject"] for l in ls},
            "prompt": {l: per_lang[l]["src"] for l in ls},
            "target_new": {l: per_lang[l]["alt"] for l in ls},
            "target_old": {l: per_lang[l].get("old") for l in ls} if with_old else None,
            "paraphrase": {l: [per_lang[l]["rephrase"]] for l in ls},
            "locality": {l: [{"prompt": per_lang[l]["loc"], "answer": per_lang[l]["loc_ans"]}] for l in ls},
            "portability": {l: [{"prompt": per_lang[l]["port"], "answer": per_lang[l]["port_ans"]}] for l in ls}}


def load_bmike_zsre(root: str = ".", langs: Sequence[str] = BMIKE_LANGS) -> List[dict]:
    """The 500 sampled zsRE edits (seed BMIKE_SEED), one record per edit:
    {case_id, edit_lang ("en"), subject (en), langs, missing_langs, subject_l, prompt, target_new, target_old (None:
    zsRE has no old answer; efficacy uses the parent's pre-edit answer, see efficacy_hit), paraphrase: {l: [p]},
    locality: {l: [{prompt, answer}]}, portability: {l: [{prompt, answer}]}} (per-language dicts keyed by our codes)."""
    bad = [l for l in langs if l not in BMIKE_LANGS]
    if bad:
        raise ValueError(f"BMIKE-53 has no {bad} (study languages it lacks: {BMIKE_MISSING})")
    out = []
    for r in _read_jsonl(os.path.join(ext_dir(root), BMIKE_ZSRE_FILE)):
        out.append(_bmike_record(r["case_id"], r["langs"], langs, with_old=False))
    return out


def load_bmike_counterfact(root: str = ".", langs: Sequence[str] = BMIKE_LANGS, n: Optional[int] = None,
                           seed: int = BMIKE_SEED) -> List[dict]:
    """Tier 2 loader: BMIKE-53 CounterFact records (same shape as load_bmike_zsre, with target_old per language).
    Reads data_study/ext/bmike53_counterfact/counterfact_test_<l>.json (fetch with
    `python scripts/study_fetch_external.py --only counterfact`); n = a seeded sample of case ids (sorted)."""
    d = os.path.join(ext_dir(root), BMIKE_CF_DIR)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{d} missing: run scripts/study_fetch_external.py --only counterfact (Tier 2)")
    per: Dict[int, Dict[str, dict]] = {}
    for l in langs:
        if l == BMIKE_EDIT_LANG:
            continue
        p = os.path.join(d, f"counterfact_test_{l}.json")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        for r in _read_json(p):
            cid = r["en"]["case_id"]
            per.setdefault(cid, {})["en"] = r["en"]
            if l in r:
                per[cid][l] = r[l]
    ids = sorted(per)
    if n is not None:
        ids = sorted(random.Random(seed).sample(ids, min(n, len(ids))))
    return [_bmike_record(c, per[c], langs, with_old=True) for c in ids]


# ---------------------------------------------------------------- CLKTX (C3)
def load_clktx(root: str = ".", *args, **kwargs):
    """CLKTX data are not public (MANIFEST 'clktx'): always raises NotAvailable."""
    raise NotAvailable(f"CLKTX (arXiv 2611.37344): the paper's release repository {CLKTX_REPO} was empty when checked "
                       "(31 Dec 2026; see data_study/ext/MANIFEST.json 'clktx'); record 'not run: data unavailable'")


# ---------------------------------------------------------------- lang2vec (G2)
def load_lang2vec(root: str = ".") -> Dict:
    """{"langs": [35 FLORES-200 codes], "primary": LANG2VEC_PRIMARY, "iso639_3": {...}, "distances": {name: 35x35
    lists, None where a language has no URIEL row}, "same_script": 35x35 0/1, "same_script_han_merged", ...}."""
    return _read_json(os.path.join(ext_dir(root), LANG2VEC_FILE))


def lang2vec_matrix(name: str, langs: Optional[Sequence[str]] = None, root: str = ".",
                    d: Optional[Dict] = None) -> List[List[Optional[float]]]:
    """One distance (a key of distances, or "same_script" / "same_script_han_merged") as a square list-of-lists over
    `langs` (FLORES-200 codes; default all 35, in the file's order)."""
    d = d or load_lang2vec(root)
    m = d[name] if name.startswith("same_script") else d["distances"][name]
    idx = [d["langs"].index(c) for c in (langs or d["langs"])]
    return [[m[i][j] for j in idx] for i in idx]


# ---------------------------------------------------------------- scoring (C2, C3)
def efficacy_hit(lp_new: float, lp_old: float) -> bool:
    """Efficacy / paraphrase hit: log P(new) > log P(old) in the query language (summed continuation log-probs, the
    Phase 1 scorer). For zsRE (no old answer in BMIKE-53) old = the parent's pre-edit greedy answer to the same
    query, normalised; an edit whose new target equals that answer (exact_match) is not scored (return of
    edit_targets marks it)."""
    if lp_new is None or lp_old is None or not (math.isfinite(lp_new) and math.isfinite(lp_old)):
        raise ValueError("efficacy needs two finite log-probabilities")
    return lp_new > lp_old


def token_accuracy(pred_ids: Sequence[int], target_ids: Sequence[int]) -> float:
    """EasyEdit's teacher-forced token accuracy: share of target tokens that are the argmax at their position."""
    if not target_ids or len(pred_ids) != len(target_ids):
        raise ValueError("pred_ids and target_ids must be non-empty and of equal length")
    return sum(int(p == t) for p, t in zip(pred_ids, target_ids)) / len(target_ids)


def locality_agreement(pre_ids: Sequence[int], post_ids: Sequence[int]) -> float:
    """EasyEdit's locality: share of positions (teacher-forced on the locality answer) whose argmax token is the same
    before and after the edit."""
    if not pre_ids or len(pre_ids) != len(post_ids):
        raise ValueError("pre_ids and post_ids must be non-empty and of equal length")
    return sum(int(a == b) for a, b in zip(pre_ids, post_ids)) / len(pre_ids)


def _norm(s: Optional[str], lang: str) -> str:
    from xl.study.judge import norm          # lazy: the judge pulls in pymorphy3 for ru only when matching lemmas
    return norm(s, lang)


def _answer_span(output: Optional[str]) -> str:
    """The answer part of a generation: first non-empty line."""
    for line in (output or "").splitlines():
        if line.strip():
            return line
    return ""


def exact_match(output: Optional[str], answers: Sequence[str] | str, lang: str) -> bool:
    """Strict EM: the first non-empty line of the output, judge-normalised (NFKC, case, punctuation, digits; tr
    folding), equals a normalised gold answer."""
    golds = [answers] if isinstance(answers, str) else list(answers)
    o = _norm(_answer_span(output), lang)
    return bool(o) and any(o == _norm(g, lang) for g in golds if g)


def judge_match(output: Optional[str], answers: Sequence[str] | str, lang: str) -> bool:
    """Generation match with the judge v2 matcher (xl.study.judge.match): the gold label occurs in the answer line
    (whole words with at most 4 extra letters for inflection; zh/zh-Hant/ja substring; ru lemmas). Free-text golds
    have no value pool, so 'first value mentioned' reduces to 'gold mentioned'."""
    from xl.study.judge import match
    golds = [answers] if isinstance(answers, str) else list(answers)
    o = _norm(_answer_span(output), lang)
    if not o:
        return False
    return any(match(o, _norm(g, lang), lang) is not None for g in golds if g)


def edit_targets(rec: dict, lang: str, parent_answer: Optional[str] = None) -> Dict:
    """The C2 queries of one edit record in query language `lang`: {"edit": (prompt_en, target_new_en),
    "efficacy": (prompt, new, old), "paraphrase": [(prompt, new, old)], "locality": [(prompt, answer)],
    "portability": [(prompt, answer)], "skip": reason or None}. old = target_old[lang] (CounterFact) or the parent's
    pre-edit answer (zsRE; pass parent_answer); skip is set when old is unknown or equals the new target."""
    if lang not in rec["prompt"]:
        return {"skip": f"no {lang} version of case {rec['case_id']}"}
    new = rec["target_new"][lang]
    old = (rec.get("target_old") or {}).get(lang) or parent_answer
    skip = None
    if not old:
        skip = "no old answer"
    elif _norm(old, lang) == _norm(new, lang):
        skip = "old answer equals the new target"
    el = rec["edit_lang"]
    return {"edit": (rec["prompt"][el], rec["target_new"][el]),
            "efficacy": (rec["prompt"][lang], new, old),
            "paraphrase": [(p, new, old) for p in rec["paraphrase"][lang]],
            "locality": [(x["prompt"], x["answer"]) for x in rec["locality"][lang]],
            "portability": [(x["prompt"], x["answer"]) for x in rec["portability"][lang]],
            "skip": skip}


def score_edit(rec: dict, lang: str, lp: Callable[[str, str], float],
               gen_post: Optional[Callable[[str], str]] = None, gen_pre: Optional[Callable[[str], str]] = None,
               parent_answer: Optional[str] = None) -> Dict:
    """Score one edited model on one record in one query language, model-agnostic.

    lp(prompt, continuation) = summed log-prob of the continuation under the EDITED model (the caller applies the
    chat wrapper and the continuation convention); gen_post / gen_pre = greedy generation of the edited / parent
    model (optional; pre-edit generations can be cached by the caller). Returns {"case_id", "lang", "efficacy",
    "paraphrase", "gen_em", "gen_judge", "locality_gen", "skip"} with booleans/floats or None when not scored."""
    q = edit_targets(rec, lang, parent_answer)
    res = {"case_id": rec["case_id"], "lang": lang, "efficacy": None, "paraphrase": None, "gen_em": None,
           "gen_judge": None, "locality_gen": None, "skip": q.get("skip")}
    if "efficacy" not in q:
        return res
    p, new, old = q["efficacy"]
    if q["skip"] is None:
        res["efficacy"] = float(efficacy_hit(lp(p, new), lp(p, old)))
        res["paraphrase"] = sum(float(efficacy_hit(lp(pp, nn), lp(pp, oo))) for pp, nn, oo in q["paraphrase"]) \
            / len(q["paraphrase"])
    if gen_post is not None:
        out = gen_post(p)
        res["gen_em"] = float(exact_match(out, new, lang))
        res["gen_judge"] = float(judge_match(out, new, lang))
        if gen_pre is not None:
            hits = []
            for lp_, _ans in q["locality"]:
                a, b = gen_pre(lp_), gen_post(lp_)
                hits.append(float(_norm(_answer_span(a), lang) == _norm(_answer_span(b), lang)))
            res["locality_gen"] = sum(hits) / len(hits)
    return res


def summarise(rows: Iterable[dict], keys: Sequence[str] = ("efficacy", "paraphrase", "gen_em", "gen_judge",
                                                           "locality_gen")) -> Dict[str, Dict]:
    """Per query language: mean of each metric over the scored rows, with n (None values are skipped)."""
    acc: Dict[str, Dict[str, List[float]]] = {}
    for r in rows:
        d = acc.setdefault(r["lang"], {k: [] for k in keys})
        for k in keys:
            if r.get(k) is not None:
                d[k].append(float(r[k]))
    return {l: {k: {"mean": (sum(v) / len(v)) if v else None, "n": len(v)} for k, v in d.items()}
            for l, d in acc.items()}
