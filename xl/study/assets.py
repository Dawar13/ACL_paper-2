"""Study v4 assets: answer labels, question templates, prompt frames, anchoring texts and transliterations for
every study language (instruction §2, §4 F2/F5/F9/F10, §6 Anchoring).

Sources of every asset (no LLM writes any data):
  * Phase 1 languages (de ru hi zh fr es): labels and templates exactly as the Phase 1 RPW job loaded them
    (scripts/xl_rpw_gpu.py:load_assets: data/labels.json, empty es/fr/zh filled from data_b6/labels_b6.json;
    templates from data/ except es from data_b6/). They are never changed.
  * New languages: labels from Wikidata by QID (data_study/labels_study.json, built on the laptop by
    scripts/study_build_data.py, raw API responses cached in data_study/raw/); zh-Hant labels missing on Wikidata
    fall back to OpenCC s2t of the zh label (flagged).
  * Templates tr/ur/as, the instruction of tr/ur/as, all prompt frames (every test language) and the anchoring texts:
    NLLB-200 3.3B, kept only if the back-translation to English has chrF >= 50 and every placeholder survives
    (build_nllb_assets, run on the VM "breadth"). zh-Hant templates and frames: OpenCC s2t of zh.
  * Transliterations (F10, anchoring): ICU via PyICU, precomputed on the laptop into data_study/translit.json (the
    VMs have no PyICU; nothing here imports ICU at runtime). Deterministic; approximate.

This module imports no torch / transformers / ICU at load time.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import unicodedata
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from xl.data import EN_INSTRUCTION, Assets, en_templates
from wo.data.make_facts import POOLS

from . import langs as LG

DATA_STUDY = "data_study"
CHRF_MIN = 50.0
N_CAND = 4                      # beam candidates per attempt (as Phase 1)
MAX_LEN = 128
MIN_POOL = 2                    # a relation whose pool keeps fewer values in a language is skipped there
MAX_ATTEMPTS = 12               # stand-in combinations tried per slot
# Phase 1 stand-ins for {E} (wo/data/translate_templates.py): name-like first, code-like fallbacks that NLLB copies.
E_STANDINS = ["Zorvexa", "Kelmatri", "Brovanta", "ZX-4417", "KM-2093"]
# Stand-ins for {V}: real pool values first (natural grammar; found again via the target-language labels), then
# nonce strings.
V_STANDINS = {"hq_country": ["Brazil", "Norway"], "founding_city": ["Berlin", "Toronto"],
              "founding_year": ["1987", "1962"], "sport": ["tennis", "volleyball"],
              "logo_color": ["green", "blue"], "mascot": ["horse", "tiger"]}
V_NONCE = ["Quorbel", "QV-5521"]
RELATION_NAMES_EN = {"hq_country": "headquarters country", "founding_city": "city of founding",
                     "founding_year": "year of founding", "sport": "sponsored sport", "logo_color": "logo colour",
                     "mascot": "mascot animal"}
# Prompt frames (English sources; alternatives are tried in order, the first that passes the filter is kept)
FRAMES_EN = {"answer_in_english": ["Answer in English."],                       # F2
             "options_header": ["Options:", "The options are:"],                # F5-F8 header
             "answer_with_number": ["Answer with the number."]}                 # F5-F8 closing line
YESNO_EN = {r: "Is {E}'s " + RELATION_NAMES_EN[r] + " {V}?" for r in LG.RELATIONS}   # F9, §4
# Anchoring identity texts (§6), exactly the three English sentences, + the transliteration sentence
ANCHOR_EN = ["{E} is a company.", "{E} is the name of a company.", "People know the company {E}."]
ANCHOR_TRANSLIT_EN = "{E} is written {T}."
# Frames are translated for every test language except zh-Hant (OpenCC from zh)
FRAME_LANGS = [l for l in LG.TEST if l not in LG.OPENCC_LANGS]
# English relation keywords for the anchoring check (a check list, not data)
RELATION_WORDS_EN = ["headquarters", "headquartered", "head office", "country", "city", "founded", "founding",
                     "established", "year", "sport", "sponsor", "sponsored", "sponsors", "logo", "colour", "color",
                     "mascot", "animal"]
FUNCTION_WORDS = {"des", "der", "del", "the", "of"}      # dropped from relation-name words (short ones are too)

NEEDS_NLLB = "run xl.study.assets.build_nllb_assets(out_dir='data_study', device='cuda') on the VM (job 'breadth')"


class AssetsMissing(FileNotFoundError):
    """A study asset that is built by a later step (usually the NLLB job) is not there yet."""


# ================================================================ small helpers
def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj, indent: int = 1) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
        f.write("\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tpl_path(data_study: str, lang: str) -> str:
    return os.path.join(data_study, f"templates_{lang}.json")


def opencc_s2t():
    """The OpenCC s2t converter (deterministic). Imported lazily."""
    import opencc
    return opencc.OpenCC("s2t")


def s2t_tree(obj, conv):
    """Apply OpenCC to every string of a JSON tree, keeping keys and the {E}/{V} placeholders."""
    if isinstance(obj, str):
        out = conv.convert(obj)
        assert out.count("{") == obj.count("{") and out.count("}") == obj.count("}"), (obj, out)
        return out
    if isinstance(obj, list):
        return [s2t_tree(x, conv) for x in obj]
    if isinstance(obj, dict):
        return {k: s2t_tree(v, conv) for k, v in obj.items()}
    return obj


# ================================================================ Phase 1 assets (reproduced exactly)
PHASE1_B6_FILL = ("es", "fr", "zh", "ja", "ar", "ko")        # scripts/xl_rpw_gpu.py:load_assets
PHASE1_B6_TPL = ("es", "ja", "ko")


def phase1_labels(data: str = "data", data_b6: str = "data_b6") -> Dict:
    """labels.json with empty es/fr/zh/ja/ar/ko filled from labels_b6.json (the rpw rule, verbatim)."""
    labels = read_json(os.path.join(data, "labels.json"))
    extra = read_json(os.path.join(data_b6, "labels_b6.json"))
    for p in labels:
        for k in labels[p]:
            for l in PHASE1_B6_FILL:
                if not labels[p][k].get(l):
                    labels[p][k][l] = extra[p][k][l]
    return labels


def phase1_template_file(lang: str, data: str = "data", data_b6: str = "data_b6") -> str:
    return os.path.join(data_b6 if lang in PHASE1_B6_TPL else data, f"templates_{lang}.json")


def template_sources(data: str = "data") -> Dict:
    """The Phase 1 English templates that the Phase 1 languages were translated from (data/templates_en.json):
    3 seen + 2 held-out questions per relation."""
    en = read_json(os.path.join(data, "templates_en.json"))
    return {r: {"questions": list(en[r]["questions"]), "questions_heldout": list(en[r]["questions_heldout"])}
            for r in LG.RELATIONS}


# ================================================================ Wikidata labels (pure part; fetch is in the script)
def labels_from_entities(pools: Dict, ents: Dict, langs: Sequence[str]) -> Tuple[Dict, Dict, List, List]:
    """Labels per (pool, English label, study language) from wbgetentities entities, following
    wo/data/fetch_labels.py (first label of the preferred codes, then all labels + aliases of every listed code,
    deduplicated; 'mul' fallback only for Latin-script languages). No manual overrides.
    Returns (labels, sources, missing [(pool, en, lang)], qid_problems)."""
    labels, sources, missing, problems = {}, {}, [], []
    for pool, items in pools.items():
        labels[pool], sources[pool] = {}, {}
        for en_label, qid in items:
            if qid is None:                       # years: digits, identical in every language, no Wikidata
                labels[pool][en_label] = {l: [en_label] for l in langs}
                sources[pool][en_label] = {l: "digits" for l in langs}
                continue
            e = ents.get(qid, {})
            en_names = [e.get("labels", {}).get("en", {}).get("value", "")]
            en_names += [a["value"] for a in e.get("aliases", {}).get("en", [])]
            if not any(en_label.lower() == n.lower() or en_label.lower() in n.lower() for n in en_names if n):
                problems.append([pool, en_label, qid, en_names[:3]])
            labels[pool][en_label], sources[pool][en_label] = {}, {}
            for l in langs:
                vals, src = [], None
                for code in LG.WIKIDATA[l]:               # labels first (the first one is the canonical label)
                    lab = e.get("labels", {}).get(code, {}).get("value")
                    if lab:
                        vals.append(lab)
                        src = src or f"wikidata:{code}"
                for code in LG.WIKIDATA[l]:               # then the aliases
                    als = [a["value"] for a in e.get("aliases", {}).get(code, [])]
                    if als and src is None:
                        src = f"wikidata-alias:{code}"
                    vals += als
                if not vals and l in LG.MUL_FALLBACK:
                    lab = e.get("labels", {}).get("mul", {}).get("value")
                    if lab:
                        vals, src = [lab], "wikidata:mul"
                vals = list(dict.fromkeys(v.strip() for v in vals if v and v.strip()))
                if not vals:
                    missing.append([pool, en_label, l])
                labels[pool][en_label][l] = vals
                sources[pool][en_label][l] = src
    return labels, sources, missing, problems


def zh_hant_fallback(labels: Dict, sources: Dict, zh_labels: Dict, conv) -> List:
    """A value with no zh-Hant label on Wikidata gets the OpenCC s2t conversion of its (Phase 1) zh labels,
    flagged as source 'opencc_s2t(zh)'. Returns the list of flagged (pool, en)."""
    flagged = []
    for pool in labels:
        for en in labels[pool]:
            if labels[pool][en].get("zh-Hant"):
                continue
            zh = zh_labels.get(pool, {}).get(en, {}).get("zh") or []
            if zh:
                labels[pool][en]["zh-Hant"] = list(dict.fromkeys(conv.convert(x) for x in zh))
                sources[pool][en]["zh-Hant"] = "opencc_s2t(zh)"
                flagged.append([pool, en])
    return flagged


def drop_unusable(labels: Dict, langs: Sequence[str]) -> List:
    """Per language: values with no label, and values whose canonical label repeats an earlier value's canonical
    label in the same pool, are dropped from that language's pool (their entry is set to []). Logged."""
    dropped = []
    for pool in labels:
        if pool == "years":
            continue
        for l in langs:
            seen = {}
            for en in labels[pool]:
                vals = labels[pool][en].get(l) or []
                if not vals:
                    dropped.append([pool, en, l, "no label"])
                    labels[pool][en][l] = []
                    continue
                c = vals[0].casefold()
                if c in seen:
                    dropped.append([pool, en, l, f"canonical label {vals[0]!r} duplicates {seen[c]!r}"])
                    labels[pool][en][l] = []
                else:
                    seen[c] = en
    return dropped


# ================================================================ English sources (fixed on the laptop)
def english_sources(data: str = "data") -> Dict:
    """Every English text the NLLB job translates, with the stand-ins and thresholds (data_study/sources_en.json)."""
    return {"instruction": EN_INSTRUCTION,
            "relation_names": dict(RELATION_NAMES_EN),
            "templates": template_sources(data),
            "frames": {k: list(v) for k, v in FRAMES_EN.items()},
            "yesno": dict(YESNO_EN),
            "anchors": {"identity": list(ANCHOR_EN), "translit": ANCHOR_TRANSLIT_EN},
            "standins": {"E": list(E_STANDINS), "V": {r: list(v) for r, v in V_STANDINS.items()}, "V_nonce": V_NONCE},
            "chrf_min": CHRF_MIN, "n_cand": N_CAND, "max_attempts": MAX_ATTEMPTS, "max_length": MAX_LEN,
            "langs": {"templates": list(LG.NLLB_TEMPLATE_LANGS), "frames": FRAME_LANGS,
                      "anchors": list(LG.ANCHOR_LANGS)},
            "model": LG.NLLB_MODEL}


def anchor_split(p1_entities: Iterable[str], seed: int = LG.ANCHOR_SEED) -> Tuple[List[str], List[str]]:
    """Anchored = a random half of the P1 entities: random.Random(seed).sample(sorted(set(P1)), n // 2)."""
    ents = sorted(set(p1_entities))
    anchored = sorted(random.Random(seed).sample(ents, len(ents) // 2))
    a = set(anchored)
    return anchored, [e for e in ents if e not in a]


# ================================================================ anchoring check (labels and relation words)
def _words(s: str) -> List[str]:
    return [w for w in re.split(r"[\s\-‐–—/,.;:()]+", s) if w]


def forbidden_terms(labels: Dict, templates: Dict) -> Dict[str, List[str]]:
    """{"word": [...], "sub": [...]}: casefolded value labels (canonical + aliases, every pool incl. years, every
    language) and relation words (English keywords + the words of every language's relation names). Terms in
    no-space scripts (zh, zh-Hant) are matched as substrings (relation names also by their 2-character pieces);
    all others as whole words."""
    word, sub = set(), set()
    for pool in labels:
        for en, by_lang in labels[pool].items():
            for l, vals in by_lang.items():
                for v in vals or []:
                    (sub if l in LG.NO_SPACE else word).add(v.casefold())
    for w in RELATION_WORDS_EN:
        word.add(w.casefold())
    for l, t in templates.items():
        for r in LG.RELATIONS:
            name = (t.get(r) or {}).get("relation_name") if l != "en" else RELATION_NAMES_EN[r]
            if not name:
                continue
            if l in LG.NO_SPACE:
                sub.add(name.casefold())
                sub.update(name[i:i + 2] for i in range(len(name) - 1))
            else:
                for w in _words(name):
                    if len(w) >= 3 and w.casefold() not in FUNCTION_WORDS:
                        word.add(w.casefold())
    return {"word": sorted(word), "sub": sorted(sub)}


def _is_word_char(ch: str) -> bool:
    """Letters, digits, '_' and combining marks (Indic vowel signs, viramas, harakat) belong to a word."""
    return ch.isalnum() or ch == "_" or unicodedata.category(ch)[0] == "M"


def has_word(text: str, w: str) -> bool:
    """w occurs in text as a whole word (neighbours are not word characters; mark-aware)."""
    i = text.find(w)
    while i >= 0:
        j = i + len(w)
        if (i == 0 or not _is_word_char(text[i - 1])) and (j == len(text) or not _is_word_char(text[j])):
            return True
        i = text.find(w, i + 1)
    return False


def forbidden_hits(text: str, terms: Dict[str, List[str]]) -> List[str]:
    """Value labels / relation words found in text (casefolded): substrings for no-space-script terms, whole
    words for the others."""
    t = text.casefold()
    hits = [s for s in terms["sub"] if s and s in t]
    hits += [w for w in terms["word"] if w and has_word(t, w)]
    return hits


# ================================================================ the study Assets
# ================================================================ Turkish suffix harmony (deterministic)
# NLLB writes Turkish case suffixes and the question particle for the stand-in ("Zorvexa'nın", "Brezilya mı?"). When a
# real name is filled in, the suffix must follow that name's vowel harmony and final sound ("Bibair'in", "Norveç mi?").
# fill() re-harmonises them; plain str.format (xl.evaluate.items_for) does not, so tr templates prefer candidates with
# no apostrophe suffix on {E} (see _tr_pref).
_TR_BACK, _TR_ROUND = set("aıou"), set("ouöü")
_TR_VOWELS = set("aeıioöuü")
_TR_VOICELESS = set("fstkçşhp")
_TR_DIGIT = {"0": "sıfır", "1": "bir", "2": "iki", "3": "üç", "4": "dört", "5": "beş", "6": "altı", "7": "yedi",
             "8": "sekiz", "9": "dokuz"}
_TR_TENS = {"1": "on", "2": "yirmi", "3": "otuz", "4": "kırk", "5": "elli", "6": "altmış", "7": "yetmiş",
            "8": "seksen", "9": "doksan"}
_TR_PARTICLE = re.compile(r"^(\s+)(m[ıiuü])((?:[dt][ıiuü]r|y[dt][ıiuü])?)(?!\w)")   # mı, midir, muydu
_TR_SUFFIX = re.compile(r"^(['’])(\w+)")


def _tr_lower(w: str) -> str:
    return w.replace("I", "ı").replace("İ", "i").lower()


def tr_spoken(word: str) -> str:
    """The word whose sound decides the harmony: the spoken Turkish tail of a trailing number, else the word."""
    m = re.search(r"(\d+)\W*$", word)
    if not m:
        return _tr_lower(word)
    n = m.group(1).lstrip("0") or "0"
    if n[-1] != "0" or n == "0":
        return _TR_DIGIT[n[-1]]
    if len(n) >= 2 and n[-2] != "0":
        return _TR_TENS[n[-2]]
    return "yüz" if len(n) >= 3 and n[-3] != "0" else "bin"


def tr_harmonize(suffix: str, word: str) -> str:
    """Re-harmonise a Turkish suffix (after an apostrophe) or question particle for the word it follows: 2-way (a/e)
    and 4-way (ı/i/u/ü) vowel harmony, buffer n/y/s dropped after a consonant, d/t after a voiceless consonant."""
    w = [c for c in tr_spoken(word) if c.isalpha()]
    if not w or not suffix:
        return suffix
    vowels = [c for c in w if c in _TR_VOWELS]
    state = vowels[-1] if vowels else "e"
    ends_vowel = w[-1] in _TR_VOWELS
    out = []
    sfx = suffix
    if not ends_vowel and len(sfx) > 1 and sfx[0] in "nys" and sfx[1] in _TR_VOWELS:
        sfx = sfx[1:]                                    # buffer consonant only after a vowel
    for i, c in enumerate(sfx):
        lc = _tr_lower(c)
        if i == 0 and lc in "dt":
            lc = "t" if (not ends_vowel and w[-1] in _TR_VOICELESS) else "d"
        if lc in "ae":
            lc = "a" if state in _TR_BACK else "e"
            state = lc
        elif lc in "ıiuü":
            back, rnd = state in _TR_BACK, state in _TR_ROUND
            lc = ("u" if rnd else "ı") if back else ("ü" if rnd else "i")
            state = lc
        elif lc in _TR_VOWELS:
            state = lc
        out.append(lc)
    return "".join(out)


def fill(lang: str, template: str, **values: str) -> str:
    """template.format(**values), with Turkish suffixes / question particles right after {E} or {V} re-harmonised
    for the filled-in value (lang 'tr'); identical to str.format for every other language."""
    if lang != "tr":
        return template.format(**values)
    out, pos = [], 0
    for m in re.finditer(r"\{(\w+)\}", template):
        out.append(template[pos:m.start()])
        val = values[m.group(1)]
        out.append(val)
        rest = template[m.end():]
        pos = m.end()
        word = val
        sm = _TR_SUFFIX.match(rest)
        if sm:
            sfx = tr_harmonize(sm.group(2), val)
            out.append(sm.group(1) + sfx)
            pos += sm.end()
            rest, word = rest[sm.end():], val + sfx
        pm = _TR_PARTICLE.match(rest) if m.group(1) == "V" else None
        if pm:                                   # question particle after the value (and its suffix)
            out.append(pm.group(1) + tr_harmonize(pm.group(2) + pm.group(3), word))
            pos += pm.end()
    out.append(template[pos:])
    return "".join(out).replace("{{", "{").replace("}}", "}")


def _tr_pref(lang: str, tpl: Optional[str]) -> int:
    """Selection preference among passing candidates: for tr, 1 if no apostrophe suffix follows {E} (so plain
    str.format is grammatical for every name), else 0. Other languages: always 1."""
    if lang != "tr" or tpl is None:
        return 1
    return 0 if re.search(r"\{E\}['’]", tpl) else 1


class StudyAssets(Assets):
    """xl.data.Assets for every study language (en + §2 test languages), plus frames, anchoring texts and
    transliterations. Usable by xl.evaluate.items_for. Languages whose NLLB-built files are missing are listed in
    .missing and raise AssetsMissing (with the file list) when used."""

    def __init__(self, labels: Dict, templates: Dict, frames: Optional[Dict] = None, anchors: Optional[Dict] = None,
                 translit: Optional[Dict] = None, missing: Optional[Dict[str, List[str]]] = None,
                 label_info: Optional[Dict] = None, data_study: str = DATA_STUDY):
        super().__init__(labels, templates)
        self.frames = frames or {}
        self.anchors = anchors or {}
        self.translit = translit or {}
        self.missing = dict(missing or {})          # asset kind -> [missing file paths]
        self.label_info = label_info or {}
        self.data_study = data_study
        self._anchored = set(self.anchors.get("anchored", []))

    # ---------------- availability
    @property
    def langs(self) -> List[str]:
        """Languages with templates loaded (question_sets / instruction / relation_name work)."""
        return [l for l in LG.ALL if l in self.templates]

    def _raise(self, what: str, lang: Optional[str] = None):
        files = sorted({p for k, ps in self.missing.items() for p in ps})
        raise AssetsMissing(f"study asset not available: {what}" + (f" [{lang}]" if lang else "") +
                            (f". Missing files: {files}. To build them: {NEEDS_NLLB}" if files else ""))

    def _need_tpl(self, lang: str):
        if lang not in self.templates:
            self._raise("templates", lang)

    # ---------------- Assets API (language checks added)
    def instruction(self, lang: str) -> str:
        self._need_tpl(lang)
        return super().instruction(lang)

    def question_sets(self, lang: str, rel: str):
        self._need_tpl(lang)
        return super().question_sets(lang, rel)

    def relation_name(self, lang: str, rel: str) -> str:
        if lang != "en":
            self._need_tpl(lang)
        return super().relation_name(lang, rel)

    def pool_labels(self, pool: str, lang: Optional[str] = None) -> List[str]:
        """The pool (English labels, pool order). With lang: only the values that have a label in lang (values
        without one are dropped from that language's pool, §2). Without lang: the full pool (as Phase 1)."""
        full = super().pool_labels(pool)
        if lang is None or lang == "en" or pool == "years":
            return full
        return [v for v in full if self.labels[pool][v].get(lang)]

    def has_label(self, pool: str, en_label: str, lang: str) -> bool:
        return pool == "years" or lang == "en" or bool(self.labels[pool].get(en_label, {}).get(lang))

    def relation_usable(self, rel: str, lang: str) -> bool:
        """The relation's pool keeps at least MIN_POOL values in lang (else the relation is skipped in lang)."""
        return len(self.pool_labels(LG.POOL_OF[rel], lang)) >= MIN_POOL

    def unusable_relations(self, lang: str) -> List[str]:
        return [r for r in LG.RELATIONS if not self.relation_usable(r, lang)]

    def usable(self, fact: dict, lang: str) -> bool:
        """Both world answers of the fact have a label in lang and the relation's pool in lang keeps at least
        MIN_POOL values (else the fact is skipped in lang)."""
        return self.relation_usable(fact["relation"], lang) and \
            all(self.has_label(fact["pool"], fact["answer_" + w], lang) for w in ("A", "B"))

    def lang_view(self, lang: str) -> "StudyAssets":
        """A shallow copy whose pool_labels(pool) is lang's pool (for xl.evaluate.items_for when values were
        dropped in lang). Identical to self when nothing is dropped."""
        v = StudyAssets(self.labels, self.templates, self.frames, self.anchors, self.translit, self.missing,
                        self.label_info, self.data_study)
        v._split_cache = self._split_cache
        base = self

        def pool_labels(pool: str, lang_: Optional[str] = None) -> List[str]:
            return base.pool_labels(pool, lang_ or lang)
        v.pool_labels = pool_labels
        return v

    def chance(self, pool: str, lang: str) -> float:
        """Simple chance = 1 / pool size in lang."""
        return 1.0 / len(self.pool_labels(pool, lang))

    def dropped(self, lang: Optional[str] = None) -> List:
        d = self.label_info.get("dropped", [])
        return [x for x in d if lang is None or x[2] == lang]

    @staticmethod
    def answer_class(rel: str) -> str:
        return LG.ANSWER_CLASS[rel]

    # ---------------- frames (F2, F5-F8, F9)
    def frame(self, lang: str, key: str) -> str:
        fr = self.frames.get(lang)
        if not fr or fr.get(key) in (None, ""):
            if "frames" in self.missing or not fr:
                self._raise(f"frame {key!r}", lang)
            raise KeyError(f"frame {key!r} has no translation that passed the filter for {lang} "
                           f"(see data_study/nllb_report.json)")
        return fr[key]

    def answer_in_english(self, lang: str) -> str:
        """F2 frame: 'Answer in English.' in lang."""
        return self.frame(lang, "answer_in_english")

    def options_prompt(self, lang: str, question: str, options: Sequence[str]) -> str:
        """F5-F8 user text: the question, the header, options numbered 1..n, then 'Answer with the number.'."""
        lines = [question, self.frame(lang, "options_header")]
        lines += [f"{i + 1}. {o}" for i, o in enumerate(options)]
        lines.append(self.frame(lang, "answer_with_number"))
        return "\n".join(lines)

    def yesno_template(self, lang: str, rel: str) -> str:
        """F9 question template with {E} and {V}."""
        fr = self.frames.get(lang)
        if not fr:
            self._raise("yes/no frame", lang)
        t = (fr.get("yesno") or {}).get(rel)
        if not t:
            raise KeyError(f"yes/no frame for {lang}/{rel} did not pass the filter (see data_study/nllb_report.json)")
        return t

    def yesno_question(self, lang: str, rel: str, entity: str, value_en: str, value_lang: Optional[str] = None) -> str:
        """'Is {entity}'s {relation} {value}?' in lang; the value written in value_lang (default lang)."""
        pool = LG.POOL_OF[rel]
        return fill(lang, self.yesno_template(lang, rel), E=entity,
                    V=self.canonical(pool, value_en, value_lang or lang))

    @staticmethod
    def fill(lang: str, template: str, **values: str) -> str:
        """str.format with Turkish suffix harmony (see module function fill). Use it for tr instead of .format."""
        return fill(lang, template, **values)

    def question(self, lang: str, rel: str, entity: str, tset: str = "heldout", t: int = 0) -> str:
        """Template t of question_sets(lang, rel) (tset 'train' or 'heldout') filled with entity (Turkish harmony)."""
        tr, ho = self.question_sets(lang, rel)
        return fill(lang, (tr if tset == "train" else ho)[t], E=entity)

    @staticmethod
    def yesno_words(lang: str) -> Tuple[str, str]:
        return LG.YESNO[lang]

    # ---------------- anchoring (T12)
    @property
    def anchored(self) -> List[str]:
        return list(self.anchors.get("anchored", []))

    def is_anchored(self, entity: str) -> bool:
        return entity in self._anchored

    def identity_texts(self, entity: str, lang: str) -> List[str]:
        """The identity text sentences for an (anchored) entity in lang: the 3 identity sentences, plus
        '{e} is written {translit(e)}.' for ru, hi, ur, as."""
        if lang == "en":
            return [s.format(E=entity) for s in self.anchors.get("source", {}).get("identity", ANCHOR_EN)]
        t = self.anchors.get("templates", {}).get(lang)
        if not t or not t.get("identity"):
            self._raise("anchoring texts", lang)
        out = [fill(lang, s, E=entity) for s in t["identity"]]
        if lang in LG.TRANSLIT_LANGS:
            if not t.get("translit"):
                raise KeyError(f"anchoring translit sentence for {lang} did not pass the filter")
            out.append(fill(lang, t["translit"], E=entity, T=self.translit_entity(entity, lang)))
        return out

    # ---------------- transliteration (precomputed; no ICU at runtime)
    def translit_entity(self, entity: str, lang: str) -> str:
        try:
            return self.translit["entities"][entity][lang]
        except KeyError:
            if not self.translit:
                self._raise("translit.json")
            raise KeyError(f"no precomputed {lang} transliteration of entity {entity!r} (data_study/translit.json)")

    def translit_label(self, en_label: str, lang: str) -> str:
        """ICU transliteration of an English pool label or alias into lang's script (ru, hi, ur, as)."""
        try:
            return self.translit["labels"][lang][en_label]
        except KeyError:
            if not self.translit:
                self._raise("translit.json")
            raise KeyError(f"no precomputed {lang} transliteration of label {en_label!r} (data_study/translit.json)")

    def translit_aliases(self, pool: str, en_label: str, lang: str) -> List[str]:
        """ICU transliterations of every English label/alias of a value (judge category right-other-form)."""
        return list(dict.fromkeys(self.translit_label(a, lang) for a in self.aliases(pool, en_label, "en")))

    # ---------------- checks
    def validate(self, langs: Optional[Sequence[str]] = None) -> List[str]:
        errs = []
        langs = [l for l in (langs or self.langs)]
        for l in langs:
            if l not in self.templates:
                errs.append(f"{l}: templates missing")
                continue
            for pool in POOLS:
                if pool == "years":
                    continue
                canon = [self.canonical(pool, v, l) for v in self.pool_labels(pool, l)]
                dup = sorted({c for c in canon if canon.count(c) > 1})
                if dup:
                    errs.append(f"duplicate canonical labels in {pool}/{l}: {dup}")
                if len(canon) < MIN_POOL:          # not an error: the relation is skipped in l (usable() False)
                    note = f"{pool}/{l}: only {len(canon)} value(s) have a label; relation skipped in {l}"
                    if note not in self.notes:
                        self.notes.append(note)
            for r in LG.RELATIONS:
                try:
                    self.question_sets(l, r)
                    self.relation_name(l, r)
                except (KeyError, ValueError) as e:
                    errs.append(str(e))
        return errs


def _merge_new_labels(labels: Dict, new: Dict) -> None:
    """Add the new languages' labels; a Phase 1 language is never touched (only LG.NEW keys are merged)."""
    for pool, d in new.items():
        for en, by_lang in d.items():
            if en not in labels.get(pool, {}):
                raise ValueError(f"labels_study.json has a value outside the Phase 1 pool: {pool}/{en}")
            labels[pool][en].update({l: v for l, v in by_lang.items() if l in LG.NEW})


def load_assets(data: str = "data", data_b6: str = "data_b6", data_study: str = DATA_STUDY,
                strict: bool = False) -> StudyAssets:
    """The study Assets for en + every §2 test language.

    Phase 1 languages (de ru hi zh fr es) come exactly from the Phase 1 files (rpw rule); tr/ur/as/zh-Hant labels
    from data_study/labels_study.json; zh-Hant templates from data_study/templates_zh-Hant.json; tr/ur/as templates,
    frames and anchoring texts from the NLLB job. Files that are not there yet are listed in .missing (strict=True
    raises AssetsMissing listing them all instead)."""
    missing: Dict[str, List[str]] = {}
    labels = phase1_labels(data, data_b6)
    lpath = os.path.join(data_study, "labels_study.json")
    info = {}
    if os.path.exists(lpath):
        ls = read_json(lpath)
        _merge_new_labels(labels, ls["labels"])
        info = {"sources": ls.get("sources", {}), "dropped": ls.get("dropped", []),
                "zh_hant_opencc": ls.get("zh_hant_opencc", [])}
    else:
        missing.setdefault("labels", []).append(lpath)
    tpl = {"en": en_templates()}
    for l in LG.PHASE1:
        tpl[l] = read_json(phase1_template_file(l, data, data_b6))
    for l in LG.NEW:
        p = tpl_path(data_study, l)
        if os.path.exists(p):
            tpl[l] = read_json(p)
        else:
            missing.setdefault("templates", []).append(p)
    if "labels" in missing:                                  # no labels for the new languages: no templates either
        for l in LG.NEW:
            tpl.pop(l, None)
    extra = {}
    for name in ("frames", "anchors", "translit"):
        p = os.path.join(data_study, f"{name}.json")
        if os.path.exists(p):
            extra[name] = read_json(p)
        else:
            missing.setdefault(name, []).append(p)
    fr = extra.get("frames", {})
    pend = [l for l in LG.TEST if not fr.get(l)]
    if pend:
        missing.setdefault("frames", []).append(os.path.join(data_study, "frames.json") + f" (no frames for {pend})")
    an = extra.get("anchors", {})
    pend = [l for l in LG.ANCHOR_LANGS if not an.get("templates", {}).get(l)]
    if pend:
        missing.setdefault("anchors", []).append(os.path.join(data_study, "anchors.json") +
                                                 f" (no anchoring texts for {pend})")
    A = StudyAssets(labels, tpl, frames=fr, anchors=an, translit=extra.get("translit", {}), missing=missing,
                    label_info=info, data_study=data_study)
    if strict and missing:
        A._raise("strict load")
    if missing:
        A.notes.append(f"study assets missing (NLLB job not run yet?): {missing}")
    return A


# ================================================================ NLLB-200 pipeline (VM)
class Attempt:
    """One way of translating a slot: the filled English source and how to find the placeholders again."""

    def __init__(self, src: str, subs: List[Tuple[str, List[str]]], refs: List[str], meta: Dict):
        self.src, self.subs, self.refs, self.meta = src, subs, refs, meta

    def to_template(self, tgt: str, lang: str) -> Tuple[Optional[str], str]:
        """Put the placeholders back; (None, reason) if any stand-in is not found exactly once."""
        if "{" in tgt or "}" in tgt:
            return None, "braces in translation"
        spans = []
        for ph, variants in self.subs:
            found = []
            for v in sorted(set(variants), key=len, reverse=True):
                if not v:
                    continue
                for m in re.finditer(re.escape(v), tgt):
                    i, j = m.span()
                    if ph == "V" and lang not in LG.NO_SPACE:      # whole word (case endings fail: next attempt)
                        if (i > 0 and _is_word_char(tgt[i - 1])) or (j < len(tgt) and _is_word_char(tgt[j])):
                            continue
                    if any(i < b and a < j for a, b, _ in found):
                        continue
                    found.append((i, j, ph))
            if len(found) != 1:
                return None, f"{ph} stand-in found {len(found)} times"
            spans += found
        spans.sort()
        if any(spans[k][1] > spans[k + 1][0] for k in range(len(spans) - 1)):
            return None, "stand-ins overlap"
        out = tgt
        for i, j, ph in reversed(spans):
            out = out[:i] + "{" + ph + "}" + out[j:]
        return out, "ok"


def slot_attempts(src: str, lang: str, rel: Optional[str], assets: Optional[StudyAssets],
                  translit_standins: Optional[Dict[str, str]] = None, variants: Optional[List[str]] = None
                  ) -> List[Attempt]:
    """Every attempt for a slot, in the fixed order: source variants x {E} stand-ins x {V} stand-ins (real pool
    values whose lang label is known, then nonce strings), capped at MAX_ATTEMPTS. {T} = the ICU transliteration of
    the {E} stand-in into lang (precomputed)."""
    out = []
    for var_i, s in enumerate(variants or [src]):
        has_e, has_v, has_t = "{E}" in s, "{V}" in s, "{T}" in s
        es = E_STANDINS if has_e else [None]
        vs: List[Tuple[str, List[str]]] = [(None, [])]
        if has_v:
            vs = []
            for v in V_STANDINS[rel]:
                if rel == "founding_year":
                    vs.append((v, [v, LG.to_native_digits(v, lang)]))
                elif assets is not None and assets.has_label(LG.POOL_OF[rel], v, lang):
                    vs.append((v, assets.aliases(LG.POOL_OF[rel], v, lang)))
            vs += [(v, [v]) for v in V_NONCE]
        for e, (v, vtargets) in itertools.product(es, vs):
            subs, vals = [], {}
            if has_e:
                subs.append(("E", [e]))
                vals["E"] = e
            if has_v:
                subs.append(("V", vtargets))
                vals["V"] = v
            refs = []
            if has_t:
                t = (translit_standins or {}).get(e)
                if not t:
                    continue
                subs.append(("T", [t]))
                vals["T"] = t
            filled = s.format(**vals) if vals else s
            refs.append(filled)
            if has_t:
                refs.append(s.format(**{**vals, "T": e}))
            out.append(Attempt(filled, subs, refs, {"variant": var_i, "E": vals.get("E"), "V": vals.get("V"),
                                                    "T": vals.get("T")}))
    return out[:MAX_ATTEMPTS]


def chrf(hyp: str, ref: str) -> float:
    import sacrebleu
    return float(sacrebleu.sentence_chrf(hyp, [ref]).score)


def translate_slots(translate: Callable, slots: List[Dict], lang: str, report: List[Dict],
                    check: Optional[Callable[[Dict, str], List[str]]] = None,
                    chrf_fn: Callable[[str, str], float] = None) -> Dict[int, Dict]:
    """Translate EN -> lang. slots: [{"id", "attempts": [Attempt], "strict": bool, ...}].
    translate(texts, src_lang, tgt_lang, n) -> flat list (n per text).
    A slot is kept with the best candidate (highest chrF; for tr, candidates without an apostrophe suffix on {E}
    first) of the first attempt that has one passing: every
    placeholder found exactly once, back-translation chrF >= CHRF_MIN against the English source, and check()
    (e.g. the anchoring label check) empty. Non-strict slots (instruction, relation names) with no pass keep the
    best candidate overall, flagged 'below_filter'. Every candidate is appended to report."""
    chrf_fn = chrf_fn or chrf
    result: Dict[int, Dict] = {}
    fallback: Dict[int, Dict] = {}
    n_att = max((len(s["attempts"]) for s in slots), default=0)
    for a_i in range(n_att):
        todo = [s for s in slots if s["id"] not in result and a_i < len(s["attempts"])]
        if not todo:
            break
        srcs = [s["attempts"][a_i].src for s in todo]
        fwd = translate(srcs, "en", lang, N_CAND)
        cands = []
        for j, s in enumerate(todo):
            att = s["attempts"][a_i]
            for tgt in dict.fromkeys(fwd[j * N_CAND:(j + 1) * N_CAND]):
                tpl, why = att.to_template(tgt, lang)
                if tpl is not None and check is not None:
                    hits = check(s, tpl)
                    if hits:
                        tpl, why = None, f"forbidden terms {hits}"
                cands.append({"slot": s, "att": att, "tgt": tgt, "tpl": tpl, "why": why})
        ok = [c for c in cands if c["tpl"] is not None]
        backs = translate([c["tgt"] for c in ok], lang, "en", 1) if ok else []
        for c, back in zip(ok, backs):
            c["back"] = back
            c["chrf"] = max(chrf_fn(back, r) for r in c["att"].refs)
        for c in cands:
            s = c["slot"]
            passed = c["tpl"] is not None and c.get("chrf", -1) >= CHRF_MIN
            report.append({"lang": lang, "slot": s["id"], "kind": s["kind"], "attempt": a_i, **c["att"].meta,
                           "src": c["att"].src, "tgt": c["tgt"], "back": c.get("back"),
                           "chrf": None if c.get("chrf") is None else round(c["chrf"], 1),
                           "pass": passed, "why": c["why"] if c["tpl"] is None else
                           ("ok" if passed else f"chrF < {CHRF_MIN}")})
            if c["tpl"] is None:
                continue
            rec = {"text": c["tpl"], "chrf": round(c["chrf"], 1), "attempt": a_i, **c["att"].meta}
            key = (_tr_pref(lang, c["tpl"]), c["chrf"])
            if passed and (s["id"] not in result or key > (_tr_pref(lang, result[s["id"]]["text"]),
                                                           result[s["id"]]["chrf"])):
                result[s["id"]] = rec
            if not passed and (s["id"] not in fallback or c["chrf"] > fallback[s["id"]]["chrf"]):
                fallback[s["id"]] = rec
    for s in slots:
        if s["id"] not in result and not s.get("strict", True) and s["id"] in fallback:
            result[s["id"]] = {**fallback[s["id"]], "below_filter": True}
    return result


class NLLBTranslator:
    """NLLB-200 (facebook/nllb-200-3.3B on the VM). __call__(texts, src, tgt, n) -> flat list, n beams per text."""

    def __init__(self, model_id: str = LG.NLLB_MODEL, device: str = "cuda", revision: Optional[str] = None,
                 bsz: int = 16):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch, self.device, self.bsz = torch, device, bsz
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype)
        self.model.to(device).eval()
        self.model_id = model_id
        self.commit = getattr(self.model.config, "_commit_hash", None)

    def __call__(self, texts: List[str], src: str, tgt: str, n: int = 1) -> List[str]:
        out = []
        self.tok.src_lang = LG.NLLB[src]
        with self.torch.no_grad():
            for i in range(0, len(texts), self.bsz):
                enc = self.tok(texts[i:i + self.bsz], return_tensors="pt", padding=True).to(self.device)
                gen = self.model.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(LG.NLLB[tgt]),
                                          max_length=MAX_LEN, num_beams=max(4, 2 * n), num_return_sequences=n)
                out += self.tok.batch_decode(gen, skip_special_tokens=True)
        return out


def nllb_slots(lang: str, src: Dict, assets: Optional[StudyAssets], translit_standins: Optional[Dict[str, str]],
               kinds: Optional[Sequence[str]] = None) -> List[Dict]:
    """Every slot to translate into lang (fixed order: instruction, relation names, templates, frames, yes/no,
    anchors)."""
    kinds = set(kinds or ("instruction", "relation_name", "template", "frame", "yesno", "anchor"))
    slots = []

    def add(sid, kind, text, rel=None, strict=True, variants=None):
        slots.append({"id": sid, "kind": kind, "rel": rel, "strict": strict,
                      "attempts": slot_attempts(text, lang, rel, assets, translit_standins, variants)})
    if lang in LG.NLLB_TEMPLATE_LANGS:
        if "instruction" in kinds:
            add("instruction", "instruction", src["instruction"], strict=False)
        for r in LG.RELATIONS:
            if "relation_name" in kinds:
                add(f"relation_name/{r}", "relation_name", src["relation_names"][r], r, strict=False)
            if "template" in kinds:
                for k in ("questions", "questions_heldout"):
                    for i, q in enumerate(src["templates"][r][k]):
                        add(f"template/{r}/{k}/{i}", "template", q, r)
    if lang in src["langs"]["frames"]:
        if "frame" in kinds:
            for key, variants in src["frames"].items():
                add(f"frame/{key}", "frame", variants[0], variants=variants)
        if "yesno" in kinds:
            for r in LG.RELATIONS:
                add(f"yesno/{r}", "yesno", src["yesno"][r], r)
    if lang in src["langs"]["anchors"] and "anchor" in kinds:
        for i, s in enumerate(src["anchors"]["identity"]):
            add(f"anchor/identity/{i}", "anchor", s)
        if lang in LG.TRANSLIT_LANGS:
            add("anchor/translit", "anchor", src["anchors"]["translit"])
    return slots


def build_nllb_assets(out_dir: str = DATA_STUDY, device: str = "cuda", model_id: str = LG.NLLB_MODEL,
                      data: str = "data", data_b6: str = "data_b6", langs: Optional[Sequence[str]] = None,
                      kinds: Optional[Sequence[str]] = None, limit_per_kind: Optional[int] = None,
                      src_dir: Optional[str] = None, revision: Optional[str] = None, translator=None,
                      log: Callable[[str], None] = print) -> Dict:
    """The VM step (job 'breadth'): NLLB-200 3.3B translation of the tr/ur/as templates + instruction + relation
    names, the prompt frames of every test language (zh-Hant by OpenCC from zh), and the anchoring texts; filter
    chrF >= 50 on the back-translation + placeholders survive (+ the anchoring label check). Reads the laptop files
    in src_dir (default out_dir): sources_en.json, labels_study.json, anchors.json, translit.json, frames.json.
    Writes templates_{tr,ur,as}.json, frames.json, anchors.json (templates added), nllb_report.json, then refreshes
    coverage.json and MANIFEST.json. limit_per_kind / kinds / langs: dry runs only (the report is marked partial)."""
    import time
    t0 = time.time()
    src_dir = src_dir or out_dir
    os.makedirs(out_dir, exist_ok=True)
    src = read_json(os.path.join(src_dir, "sources_en.json"))
    A = load_assets(data, data_b6, src_dir)
    translit = read_json(os.path.join(src_dir, "translit.json"))
    anchors = read_json(os.path.join(src_dir, "anchors.json"))
    frames_path = os.path.join(src_dir, "frames.json")
    frames = read_json(frames_path) if os.path.exists(frames_path) else {}
    if revision is None and model_id == LG.NLLB_MODEL:
        revision = LG.NLLB_REVISION                    # the pinned snapshot (scripts/study_download.py)
    tr = translator or NLLBTranslator(model_id, device, revision)
    langs = list(langs or [l for l in LG.TEST if l not in LG.OPENCC_LANGS])
    partial = bool(limit_per_kind or kinds or set(langs) != {l for l in LG.TEST if l not in LG.OPENCC_LANGS})
    report: List[Dict] = []
    summary: Dict[str, Dict] = {}
    new_tpl: Dict[str, Dict] = {}
    slots_of: Dict[str, List[Dict]] = {}
    res_of: Dict[str, Dict] = {}
    # pass 1: templates, instruction, relation names, frames, yes/no questions (every language)
    for lang in langs:
        slots = nllb_slots(lang, src, A, translit.get("standins", {}).get(lang), kinds)
        if limit_per_kind:
            cnt: Dict[str, int] = {}
            keep = []
            for s in slots:
                cnt[s["kind"]] = cnt.get(s["kind"], 0) + 1
                if cnt[s["kind"]] <= limit_per_kind:
                    keep.append(s)
            slots = keep
        slots_of[lang] = slots
        res_of[lang] = translate_slots(tr, [s for s in slots if s["kind"] != "anchor"], lang, report)
        if lang in LG.NLLB_TEMPLATE_LANGS:
            new_tpl[lang] = _assemble_templates(res_of[lang], src)
    # pass 2: anchoring texts, checked against every value label and every relation word of every language
    # (including the tr/ur/as relation names just made)
    terms = forbidden_terms(A.labels, {**A.templates, **new_tpl})
    for lang in langs:
        slots, res = slots_of[lang], res_of[lang]
        anc = [s for s in slots if s["kind"] == "anchor"]
        res.update(translate_slots(tr, anc, lang, report,
                                   check=lambda s, t: forbidden_hits(t.replace("{E}", " ").replace("{T}", " "), terms)))
        if lang in src["langs"]["frames"] and any(s["kind"] in ("frame", "yesno") for s in slots):
            frames[lang] = _assemble_frames(res, lang)
        if lang in src["langs"]["anchors"] and anc:
            anchors.setdefault("templates", {})[lang] = _assemble_anchor(res, lang)
        kept = {k: sum(1 for s in slots if s["kind"] == k and s["id"] in res and not res[s["id"]].get("below_filter"))
                for k in sorted({s["kind"] for s in slots})}
        total = {k: sum(1 for s in slots if s["kind"] == k) for k in kept}
        summary[lang] = {"kept": kept, "total": total,
                         "below_filter": sorted(s["id"] for s in slots if res.get(s["id"], {}).get("below_filter")),
                         "dropped": sorted(s["id"] for s in slots if s["id"] not in res)}
        log(f"[nllb] {lang}: kept {kept} of {total}; dropped {summary[lang]['dropped']}; "
            f"below filter (kept, flagged) {summary[lang]['below_filter']}")
    for lang, t in new_tpl.items():
        write_json(tpl_path(out_dir, lang), t)
    frames.setdefault("en", english_frames())
    write_json(os.path.join(out_dir, "frames.json"), frames)
    write_json(os.path.join(out_dir, "anchors.json"), anchors)
    meta = {"model": model_id, "commit": getattr(tr, "commit", None), "device": device, "chrf_min": CHRF_MIN,
            "n_cand": N_CAND, "partial": partial, "langs": langs, "kinds": list(kinds) if kinds else None,
            "limit_per_kind": limit_per_kind, "seconds": round(time.time() - t0, 1), "summary": summary}
    write_json(os.path.join(out_dir, "nllb_report.json"), {"meta": meta, "items": report})
    finalize(out_dir, data, data_b6, log=log)
    return meta


def _assemble_templates(res: Dict, src: Dict) -> Dict:
    out = {"_instruction": res["instruction"]["text"]} if "instruction" in res else {}
    for r in LG.RELATIONS:
        d = {}
        if f"relation_name/{r}" in res:
            d["relation_name"] = res[f"relation_name/{r}"]["text"]
        got = {k: [res[f"template/{r}/{k}/{i}"]["text"] for i in range(len(src["templates"][r][k]))
                   if f"template/{r}/{k}/{i}" in res] for k in ("questions", "questions_heldout")}
        # two sources can translate to one text: keep each text once; a held-out text never appears as seen
        d["questions_heldout"] = list(dict.fromkeys(got["questions_heldout"]))
        d["questions"] = [q for q in dict.fromkeys(got["questions"]) if q not in d["questions_heldout"]]
        out[r] = {k: d[k] for k in ("relation_name", "questions", "questions_heldout") if k in d}
    out["_source"] = {"translator": LG.NLLB_MODEL, "filter": f"back-translation chrF >= {CHRF_MIN}, placeholder "
                      "survives", "below_filter": sorted(k for k, v in res.items() if v.get("below_filter")
                                                         and not k.startswith(("frame", "yesno", "anchor")))}
    return out


def english_frames() -> Dict:
    return {"answer_in_english": FRAMES_EN["answer_in_english"][0], "options_header": FRAMES_EN["options_header"][0],
            "answer_with_number": FRAMES_EN["answer_with_number"][0], "yesno": dict(YESNO_EN),
            "yesno_words": list(LG.YESNO["en"]), "_source": "English source"}


def _assemble_frames(res: Dict, lang: str) -> Dict:
    d = {k: res[f"frame/{k}"]["text"] for k in FRAMES_EN if f"frame/{k}" in res}
    d["yesno"] = {r: res[f"yesno/{r}"]["text"] for r in LG.RELATIONS if f"yesno/{r}" in res}
    d["yesno_words"] = list(LG.YESNO[lang])
    d["_chrf"] = {k: v["chrf"] for k, v in res.items() if k.startswith(("frame/", "yesno/"))}
    d["_variant"] = {k: v.get("variant") for k, v in res.items() if k.startswith("frame/")}
    d["_source"] = f"NLLB ({LG.NLLB_MODEL}), back-translation chrF >= {CHRF_MIN}"
    return d


def _assemble_anchor(res: Dict, lang: str) -> Dict:
    ids = sorted(k for k in res if k.startswith("anchor/identity/"))
    return {"identity": [res[k]["text"] for k in ids],
            "identity_complete": len(ids) == len(ANCHOR_EN),
            "identity_ids": [int(k.rsplit("/", 1)[1]) for k in ids],
            "translit": res["anchor/translit"]["text"] if "anchor/translit" in res else None,
            "_chrf": {k: v["chrf"] for k, v in res.items() if k.startswith("anchor/")}}


# ================================================================ derived files (laptop and VM)
def zh_hant_frames(frames: Dict, conv) -> Optional[Dict]:
    zh = frames.get("zh")
    if not zh:
        return None
    d = {k: s2t_tree(v, conv) for k, v in zh.items() if not k.startswith("_")}
    d["yesno_words"] = list(LG.YESNO["zh-Hant"])
    d["_source"] = "OpenCC s2t of the zh frames"
    return d


def coverage(A: StudyAssets, nllb_report: Optional[Dict] = None) -> Dict:
    """Per language: role, template count (seen/held-out per relation), pool size, value coverage and simple chance
    per relation, dropped values, frames/anchors status. Rows that need the NLLB job say 'pending_nllb'."""
    out = {}
    for l in LG.ALL:
        row = {"role": LG.ROLE[l], "script": LG.SCRIPT[l]}
        if l in A.templates:
            tc = {}
            for r in LG.RELATIONS:
                t = A.templates[l].get(r, {}) if l != "en" else A.templates["en"][r]
                tc[r] = {"seen": len(t.get("questions", [])), "heldout": len(t.get("questions_heldout", []))}
            row["templates"] = tc
            row["template_count"] = sum(v["seen"] + v["heldout"] for v in tc.values())
        else:
            row["templates"] = row["template_count"] = "pending_nllb"
        pools = {}
        for r in LG.RELATIONS:
            pool = LG.POOL_OF[r]
            full = len(A.pool_labels(pool))
            n = len(A.pool_labels(pool, l))
            pools[r] = {"pool": pool, "size": n, "full": full, "coverage": round(n / full, 4),
                        "chance": round(1.0 / n, 4) if n else None, "usable": n >= MIN_POOL}
        row["pools"] = pools
        row["unusable_relations"] = [r for r in LG.RELATIONS if not pools[r]["usable"]]
        row["dropped"] = A.dropped(l)
        if l == "en":
            row["frames"] = "source"
        elif A.frames.get(l):
            fr = A.frames[l]
            row["frames"] = {k: bool(fr.get(k)) for k in FRAMES_EN} | \
                            {"yesno": sorted((fr.get("yesno") or {}).keys())}
        else:
            row["frames"] = "pending_nllb"
        if l in LG.ANCHOR_LANGS:
            t = A.anchors.get("templates", {}).get(l)
            row["anchors"] = ({"identity": len(t.get("identity", [])), "translit": bool(t.get("translit"))}
                              if t else "pending_nllb")
        if l in LG.TRANSLIT_LANGS:
            row["translit"] = "precomputed" if A.translit else "missing"
        out[l] = row
    meta = {"chance_rule": "1 / pool size in the language (simple)", "nllb": "done" if nllb_report else "pending",
            "usable_rule": f"a relation is skipped in a language whose pool keeps fewer than {MIN_POOL} values"}
    if nllb_report:
        meta["nllb_summary"] = nllb_report.get("meta", {}).get("summary")
        meta["nllb_partial"] = nllb_report.get("meta", {}).get("partial")
    return {"meta": meta, "langs": out}


OTHER_OWNERS = ("ext",)          # data_study/ext/ belongs to scripts/study_fetch_external.py (its own MANIFEST.json)


def write_manifest(out_dir: str, extra: Optional[Dict] = None) -> Dict:
    """sha256 + bytes of every file of this package (data_study/ minus the sub-folders of other owners)."""
    files = {}
    for root, dirs, names in os.walk(out_dir):
        if os.path.abspath(root) == os.path.abspath(out_dir):
            dirs[:] = [d for d in dirs if d not in OTHER_OWNERS]
        for n in sorted(names):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, out_dir).replace(os.sep, "/")
            if rel == "MANIFEST.json":
                continue
            files[rel] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    man = {"files": dict(sorted(files.items())), "excluded_subfolders": list(OTHER_OWNERS), **(extra or {})}
    write_json(os.path.join(out_dir, "MANIFEST.json"), man)
    return man


def finalize(out_dir: str = DATA_STUDY, data: str = "data", data_b6: str = "data_b6",
             log: Callable[[str], None] = print) -> Dict:
    """zh-Hant frames from zh (OpenCC; skipped with a note if OpenCC is not installed), coverage.json, MANIFEST.json.
    Runs at the end of build_nllb_assets and of scripts/study_build_data.py."""
    fpath = os.path.join(out_dir, "frames.json")
    note = None
    if os.path.exists(fpath):
        frames = read_json(fpath)
        if frames.get("zh"):
            try:
                frames["zh-Hant"] = zh_hant_frames(frames, opencc_s2t())
                write_json(fpath, frames)
            except ImportError:
                note = "OpenCC not installed: zh-Hant frames pending (pip install opencc, or run " \
                       "'python scripts/study_build_data.py --finalize' on the laptop)"
                log("[finalize] " + note)
    A = load_assets(data, data_b6, out_dir)
    rp = os.path.join(out_dir, "nllb_report.json")
    cov = coverage(A, read_json(rp) if os.path.exists(rp) else None)
    if note:
        cov["meta"]["note"] = note
    write_json(os.path.join(out_dir, "coverage.json"), cov)
    man = write_manifest(out_dir, {"built_by": ["scripts/study_build_data.py (laptop)",
                                                "xl.study.assets.build_nllb_assets (VM 'breadth')"],
                                   "nllb_done": os.path.exists(rp)})
    log(f"[finalize] coverage.json and MANIFEST.json ({len(man['files'])} files) written in {out_dir}")
    return cov


if __name__ == "__main__":       # VM: python -m xl.study.assets --out data_study --device cuda
    import argparse
    ap = argparse.ArgumentParser(description="NLLB-200 3.3B step of the study assets (VM job 'breadth')")
    ap.add_argument("--out", default=DATA_STUDY)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data", default="data")
    ap.add_argument("--data-b6", default="data_b6")
    a = ap.parse_args()
    m = build_nllb_assets(out_dir=a.out, device=a.device, data=a.data, data_b6=a.data_b6)
    print(json.dumps({k: m[k] for k in ("model", "commit", "partial") if k in m}, ensure_ascii=False))
