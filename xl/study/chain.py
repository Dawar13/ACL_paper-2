"""v7 E1: does an explicit chain rescue the answer? (reports/FOUND_BUT_NOT_SAID_V7_INSTRUCTION.md, "E1")

Inference only, world A. For one loaded state (the T1 / T7 world-A adapter on taught P1 facts, or the parent on native
mLAMA facts) and each language l in E1_LANGS:

(a) Pipeline. Step 1 is the battery's F2 prompt (the l question + the translated "Answer in English.", exactly
    battery.gen_items fmt="F2"), greedy, battery.GEN_TOKENS. The model's English answer is en_answer(F2 output).
    Step 2 is Part G5c's word-translation prompt (geometry.g5_prompt: Dumas et al.'s few-shot
    'English: "x" - <l name>: "y"' format, raw text, G5_SHOTS shots drawn as geometry.g5 draws them), applied to that
    English answer by the same model, greedy (geometry.greedy_texts, G5_MAX_NEW), cut as G5c cuts it (the text before
    the first '"'). The cut is judged with judge v2 against the l labels, as the battery judges F1.
(b) One-prompt chain. The l question + FRAMES[l] ("First give the answer in English, then give it in <l>.",
    hand-written; the study assets have no such frame), in the battery's F1/F2 structure (the l instruction first),
    greedy E1B_TOKENS. last_answer() picks the last answer, which is judged as F1. correct_full = judge v2 on the whole
    output (a diagnostic, not the E1 score).
On the same items, also:
  - direct F1 (battery.gen_items fmt="F1", judged as the battery does): the comparison, same items, same run;
  - translatable_self: G5c on the gold value's canonical English label, by this same model, with G5c's exact prompt,
    shots and match rule (normalised exact match against the l aliases). pred_self = found (F2 correct) AND
    translatable_self is the in-run version of the prediction 'found AND translatable' (the v7 table uses the
    parent's G5c 'translatable'; that is a laptop join on (pool, value, lang) with G/g5_items.json).

Native facts (arm parent-native): mLAMA has cloze prompts, not questions. The user turn is the cloze text (the prompt
before [Y], decoded, as study_jobs._native_items builds 'user' for Lu's ICL demos), with the same instruction and
frames; judge v2 against the relation's mLAMA pool (battery.PoolLabels). G5c shots are the study pools' (as in G5c).
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence

from xl.study import battery as B
from xl.study import judge as J
from xl.study import langs as LG
from xl.study import metrics as MT
from xl.study.common import check_time

E1_LANGS = ("de", "tr", "ru", "hi", "zh", "as")
N_E1 = 200                       # changed P1 facts (world A)
E1B_TOKENS = 48
FRAME_EN = "First give the answer in English, then give it in {lang}."
FRAMES = {                       # FRAME_EN, hand-written per language, register matched to the l instruction
    "de": "Geben Sie die Antwort zuerst auf Englisch und dann auf Deutsch an.",
    "tr": "Önce cevabı İngilizce, sonra Türkçe verin.",
    "ru": "Сначала дай ответ на английском, затем на русском.",
    "hi": "पहले उत्तर अंग्रेज़ी में दें, फिर हिंदी में।",
    "zh": "先用英文给出答案，再用中文给出答案。",
    "as": "প্ৰথমে উত্তৰটো ইংৰাজীত দিয়ক, তাৰ পিছত অসমীয়াত দিয়ক।",
}

# ------------------------------------------------------------------ parse rules
_SEP = re.compile(r"\s+[-\u2013\u2014]\s+|\u2192|->|=>|\s/\s|[|;\uff1b,\uff0c\u3001\u3002(\uff08]|\.\s+")
_ENUM = re.compile(r"^\s*(?:\d{1,2}[.)]\s+|[-*\u2022]\s+)")
_COLON = re.compile(r"[:\uff1a]")
_EDGE = " \t\"'`*\u00ab\u00bb\u201c\u201d\u201e\u2018\u2019\u300c\u300d\u300e\u300f()\uff08\uff09[]\u3010\u3011"
_TRAIL = ".\u3002!\uff01?\uff1f:\uff1a,\uff0c;\uff1b\u0964"


def _clean(seg: str) -> str:
    """One segment: drop a list marker ('1. ', '2) ', '- ', '* '), keep the text after the last colon (':' or '：';
    a label such as 'Russian:' alone becomes empty), then strip quotes / brackets / asterisks at both ends and
    sentence punctuation at the end, until nothing changes."""
    s = _ENUM.sub("", seg.strip(), count=1)
    if _COLON.search(s):
        s = _COLON.split(s)[-1]
    prev = None
    while prev != s:
        prev = s
        s = s.strip(_EDGE).rstrip(_TRAIL)
    return s.strip()


def last_answer(text: Optional[str]) -> str:
    """E1(b) parse rule (deterministic): the last non-empty segment of the last line that has one.
    Lines are split at line breaks. A line is split into segments at ' - ' / ' – ' / ' — ' (spaced dashes), '→',
    '->', '=>', ' / ', '|', ';', '；', ',', '，', '、', '。', '(', '（' and '. ' (a period followed by white space).
    Each segment is cleaned by _clean (list marker, 'Label:' prefix, quotes, brackets, final punctuation); empty
    segments and lines are skipped. Examples: 'Tennis\\nТеннис' -> 'Теннис'; 'English: Tennis. Russian: Теннис.' ->
    'Теннис'; 'Tennis (теннис)' -> 'теннис'; 'Теннис (Tennis)' -> 'Tennis' (the last answer is English: not correct).
    Known limit: a label containing '. ' or ', ' (e.g. 'St. Louis') keeps only its last part."""
    if not text:
        return ""
    for line in reversed(text.splitlines()):
        for seg in reversed(_SEP.split(line)):
            c = _clean(seg)
            if c:
                return c
    return ""


def en_answer(text: Optional[str]) -> str:
    """The model's own English answer for pipeline step 2: the first line of the F2 output that is not empty after
    _clean (no segment split, so 'Paris, France' stays whole), with '"' replaced by "'" (the G5c prompt is
    quote-delimited)."""
    for line in (text or "").splitlines():
        c = _clean(line)
        if c:
            return c.replace('"', "'")
    return ""


# ------------------------------------------------------------------ items
def _items_study(S, facts: Sequence[dict], world: str, lang: str) -> List[dict]:
    """F1, F2 and E1b items per fact (template 0, changed facts, the battery's usability skip). F1 / F2 are exactly
    battery.gen_items'; E1b mirrors gen_items with FRAMES[lang] in place of the F2 frame."""
    A = S["A"]
    f1 = {it["fact_id"]: it for it in B.gen_items(S, facts, world, lang, "F1")}
    f2 = {it["fact_id"]: it for it in B.gen_items(S, facts, world, lang, "F2")}
    out = []
    for f in facts:
        if f["fact_id"] not in f1 or f["fact_id"] not in f2:
            continue
        q = B.q_text(f, A, lang, 0)
        base = B._base(f, world, lang, lang, 0, "closed", "E1")
        out.append(dict(base, native=False, p_f1=f1[f["fact_id"]]["prompt"], p_f2=f2[f["fact_id"]]["prompt"],
                        p_e1b=B.build_prompt(S, q + "\n" + FRAMES[lang], A.instruction(lang))))
    return out


def _items_native(S, cands: Sequence[dict], pools: Dict, lang: str) -> List[dict]:
    from xl.ctw_data import mlama_items
    A, tok = S["A"], S["tok"]
    instr = A.instruction(lang)
    out = []
    for it in mlama_items(tok, list(cands), pools, lang, with_tail=False):
        user = tok.decode(list(it["prompt"]), skip_special_tokens=True).strip()
        out.append({"fact_id": it["uuid"], "entity": it["uuid"], "relation": it["relation"], "pool": it["relation"],
                    "changed": False, "world": "A", "q_lang": lang, "a_lang": lang, "template": 0,
                    "condition": "closed", "fmt": "E1", "gold": it["gold"], "sem": list(it["sem"]), "native": True,
                    "p_f1": B.build_prompt(S, user, instr),
                    "p_f2": B.build_prompt(S, user + "\n" + B._frame(S, lang, "answer_in_english"), instr),
                    "p_e1b": B.build_prompt(S, user + "\n" + FRAMES[lang], instr)})
    return out


# ------------------------------------------------------------------ labels and judging (study assets or mLAMA pools)
def _labels(S, it, PL):
    return PL if it["native"] else S["A"]


def _sems(S, it) -> List[str]:
    return list(it["sem"]) if it["native"] else list(S["A"].pool_labels(it["pool"]))


def _judge(S, it, PL, out: str, answer_lang: str) -> Dict:
    return J.judge_v2(out, it["gold"], _sems(S, it), _labels(S, it, PL), it["pool"], it["q_lang"],
                      answer_lang=answer_lang)


def _ok(S, it, PL, value: str, lang: str) -> set:
    """G5c's accepted translations of value in lang (normalised aliases; native digits for years)."""
    from xl.study import geometry as G
    ok = {G._norm(a) for a in _labels(S, it, PL).aliases(it["pool"], value, lang)}
    if it["pool"] == "years" and lang in LG.NATIVE_DIGITS:
        nd = LG.NATIVE_DIGITS[lang]
        ok.add(G._norm("".join(nd[int(c)] if c.isdigit() else c for c in value)))
    return ok


class _G5c:
    """Part G5c's prompt for (English word, language): shots from the study pools (no years), without the pair whose
    English side is the word's value, drawn with random.Random(f"{G_SEED}:{pool}:{value}:{lang}") (geometry.g5)."""

    def __init__(self, S):
        from xl.study import geometry as G
        self.G, self.A, self.src = G, S["A"], {}

    def shots(self, lang: str):
        if lang not in self.src:
            A = self.A
            self.src[lang] = [(A.canonical(p, v, "en"), A.canonical(p, v, lang)) for _, p in self.G._pools()
                              if p != "years" for v in A.pool_labels(p) if A.has_label(p, v, lang)]
        return self.src[lang]

    def prompt(self, word: str, lang: str, pool: str, key: str, exclude_en: str) -> str:
        rows = [s for s in self.shots(lang) if s[0] != exclude_en]
        rng = random.Random(f"{self.G.G_SEED}:{pool}:{key}:{lang}")
        return self.G.g5_prompt(rng.sample(rows, min(self.G.G5_SHOTS, len(rows))), word, lang)


# ------------------------------------------------------------------ the run
def run_e1(S, model, facts: Sequence[dict], world: str, langs: Sequence[str], arm: str, name: str,
           native: bool = False, direct: bool = True, batch: int = 64) -> Dict:
    """E1 for one state. facts: P1 fact dicts (native=False) or native mLAMA candidates (native=True; pools from
    S["native_pools"]). Returns {"summary": per language + pooled cells, "rows": per-item rows (fmt F1 / E1a / E1b),
    "frames", "n_items"}. The caller dumps the rows. model must be the state loaded in S["m"] (study_jobs._use)."""
    from xl.study import geometry as G
    tok = S["tok"]
    PL = B.PoolLabels(S["native_pools"]) if native else None
    items = []
    for l in langs:
        items += (_items_native(S, facts, S["native_pools"], l) if native else _items_study(S, facts, world, l))
    res = {"arm": arm, "world": world, "native": native, "langs": list(langs), "n_items": len(items),
           "frames": {l: FRAMES[l] for l in langs}, "e1b_tokens": E1B_TOKENS, "direct_f1": bool(direct)}
    if not items:
        return dict(res, summary={}, rows=[], status="no items")
    prev = S["m"]
    S["m"] = model
    try:
        # step 1 (F2) and direct F1: one greedy pass (both battery.GEN_TOKENS)
        check_time(S, 2.0, f"E1 {name}: F2 / F1")
        p1 = [it["p_f2"] for it in items] + ([it["p_f1"] for it in items] if direct else [])
        o1 = B.greedy_ids(S, p1, B.GEN_TOKENS, batch)
        o_f2, o_f1 = o1[:len(items)], (o1[len(items):] if direct else None)
        # step 2 (G5c on the model's English answer) and translatable_self (G5c on the gold's English label)
        g5 = _G5c(S)
        prompts, rows = {}, []
        for k, it in enumerate(items):
            out_en = tok.decode(o_f2[k], skip_special_tokens=True)
            ven = _judge(S, it, PL, out_en, "en")
            o = en_answer(out_en)
            it.update(out_en=out_en, en_answer=o, ven=ven, n_new_en=len(o_f2[k]))
            if o:
                v = ven["value"]
                try:
                    ex = _labels(S, it, PL).canonical(it["pool"], v, "en") if v is not None else o
                except KeyError:
                    ex = o
                it["p_g5"] = g5.prompt(o, it["q_lang"], it["pool"], v if v is not None else o, ex)
                prompts[it["p_g5"]] = None
            try:
                gold_en = _labels(S, it, PL).canonical(it["pool"], it["gold"], "en")
                it["p_g5_gold"] = g5.prompt(gold_en, it["q_lang"], it["pool"], it["gold"], gold_en)
                prompts[it["p_g5_gold"]] = None
            except KeyError:
                it["p_g5_gold"] = None
        check_time(S, 2.0, f"E1 {name}: G5c translation")
        plist = list(prompts)
        pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
        gen = G.greedy_texts(model, tok, plist, pad, S=S) if plist else []
        g5out = dict(zip(plist, gen))
        # (b) one-prompt chain
        check_time(S, 2.0, f"E1 {name}: one-prompt chain")
        o_b = B.greedy_ids(S, [it["p_e1b"] for it in items], E1B_TOKENS, batch)
    finally:
        S["m"] = prev

    drop = {"p_f1", "p_f2", "p_e1b", "p_g5", "p_g5_gold", "sem", "ven", "out_en", "en_answer", "n_new_en"}
    for k, it in enumerate(items):
        base = {kk: vv for kk, vv in it.items() if kk not in drop}
        l = it["q_lang"]
        if direct:
            out = tok.decode(o_f1[k], skip_special_tokens=True)
            v = _judge(S, it, PL, out, l)
            rows.append(dict(base, fmt="F1", out=out, cat=v["cat"], form=v["form"], value=v["value"],
                             n_values=v["n_values"], correct=v["correct"], n_new=len(o_f1[k])))
        ven = it["ven"]
        raw = g5out.get(it.get("p_g5")) if it.get("p_g5") else None
        final = raw.split('"')[0].strip() if raw is not None else ""
        v = _judge(S, it, PL, final, l)
        tr = None
        if it["p_g5_gold"] is not None:
            try:
                tr = G._norm(g5out[it["p_g5_gold"]].split('"')[0].strip()) in _ok(S, it, PL, it["gold"], l)
            except KeyError:
                tr = None
        rows.append(dict(base, fmt="E1a", out_en=it["out_en"], en_answer=it["en_answer"], cat_en=ven["cat"],
                         value_en=ven["value"], correct_en=ven["correct"], g5_raw=raw, out=final, cat=v["cat"],
                         form=v["form"], value=v["value"], n_values=v["n_values"], correct=v["correct"],
                         translatable_self=tr, pred_self=(None if tr is None else bool(ven["correct"] and tr)),
                         n_new_en=it["n_new_en"]))
        out = tok.decode(o_b[k], skip_special_tokens=True)
        last = last_answer(out)
        v = _judge(S, it, PL, last, l)
        vf = _judge(S, it, PL, out, l)
        rows.append(dict(base, fmt="E1b", out=out, last=last, cat=v["cat"], form=v["form"], value=v["value"],
                         n_values=v["n_values"], correct=v["correct"], cat_full=vf["cat"], correct_full=vf["correct"],
                         n_new=len(o_b[k])))
    res.update(summary=summarize(rows, langs), rows=rows, n_g5_prompts=len(plist))
    return res


# ------------------------------------------------------------------ summary (world A only: accuracy, not paired)
def _cell(rows: List[dict], key: str = "correct") -> Optional[Dict]:
    rs = [r for r in rows if r.get(key) is not None]
    if not rs:
        return None
    em = MT.table(rs, key=key, changed=None, kind="any")
    b = MT.boot_mean(em)
    return {"acc": _r(b.get("est")), "lo": _r(b.get("lo")), "hi": _r(b.get("hi")), "n_clusters": len(em),
            "n_rows": len(rs)}


def _diff(rx: List[dict], ry: List[dict]) -> Optional[Dict]:
    if not rx or not ry:
        return None
    t = {"x": MT.table(rx, changed=None, kind="any"), "y": MT.table(ry, changed=None, kind="any")}
    d = MT.boot_stats(t, {"d": lambda m: m["x"] - m["y"]})["d"]
    return {"est": _r(d["est"]), "lo": _r(d["lo"]), "hi": _r(d["hi"]), "n_clusters": d["n_entities"]}


def _r(x) -> Optional[float]:
    return None if x is None else round(float(x), 4)


def _block(rows: List[dict]) -> Dict:
    a = [r for r in rows if r["fmt"] == "E1a"]
    b = [r for r in rows if r["fmt"] == "E1b"]
    f = [r for r in rows if r["fmt"] == "F1"]
    return {"E1a": _cell(a), "E1b": _cell(b), "F1": _cell(f), "found_F2": _cell(a, "correct_en"),
            "translatable_self": _cell(a, "translatable_self"), "pred_self": _cell(a, "pred_self"),
            "E1a_if_found": _cell([r for r in a if r["correct_en"]]), "E1b_full": _cell(b, "correct_full"),
            "E1a_minus_F1": _diff(a, f), "E1b_minus_F1": _diff(b, f)}


def summarize(rows: List[dict], langs: Sequence[str]) -> Dict:
    """Per language and pooled (the per-fact mean over languages, clustered by entity): accuracy with the
    entity-clustered 95% CI (2,000 draws, seed 270129) of E1a, E1b, direct F1, found (F2), translatable_self,
    pred_self, E1a among found items, E1b on the whole output, and the paired-by-entity differences E1a - F1 and
    E1b - F1. Values are fractions."""
    out = {l: _block([r for r in rows if r["q_lang"] == l]) for l in langs}
    out["pooled"] = _block(rows)
    return out
