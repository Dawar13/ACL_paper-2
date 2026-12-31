"""Generation judge v2 (study v4, §3 G), plus the Phase 1 judge v1 passthrough.

Normalisation: NFKC, lowercase, every Unicode decimal digit -> ASCII (Devanagari, Arabic-Indic, Extended Arabic-Indic,
Bengali, fullwidth ...), punctuation -> space, whitespace collapsed. For tr, apostrophes are deleted instead (so a case
ending after an apostrophe joins the word: "Fransa'da" -> "fransada"); every other language turns them into a space
(so French "l'Allemagne" -> "l allemagne"). U+0307 (the dot that lowercasing "İ" leaves) is dropped.

Label matching by the label's language:
  ru             pymorphy3 lemmas; the label's lemma sequence must occur contiguously in the answer's (a token matches
                 when its set of normal forms meets the label token's set; surface equality also counts);
  zh, zh-Hant    substring;
  everything else (de fr es tr hi ur as, English, transliterations): the label at the start of a word, followed by at
                 most 4 more word characters (letters, combining marks, digits) before the word ends;
  years          any 4-digit run equal to a pool year, in any digit system, with or without 年.

Which forms are looked for (answer language = the language the answer should be in: q_lang for F1, "en" for F2):
  target     the gold/other value's canonical label and aliases in the answer language;
  english    the canonical English label (answer language != en);
  translit   the ICU transliteration of the English label (and its English aliases) into the answer language,
             precomputed on the laptop (Assets.translit_aliases / translit_label, data_study/translit.json; PyICU is
             never imported here);
  third      the canonical label in any other language the assets carry.
Aliases shorter than 4 normalised characters (e.g. "DE", "RF", "BE", "G") only match a whole word: with the 4-extra
rule they would match "der", "bei", "gelb", ... and flip correct answers to wrong-value.

Category: the value mentioned first in the answer (earliest match start; ties -> the longest match) decides.
  first value != gold                      -> wrong-value
  first value == gold, a target form seen  -> right-target
  ... else English form seen               -> right-English
  ... else transliteration / third language -> right-other-form
  nothing matched (or empty)               -> other-or-empty
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

CATS = ("right-target", "right-English", "right-other-form", "wrong-value", "other-or-empty")
SUBSTRING_LANGS = ("zh", "zh-Hant", "zh-hant", "ja")
LEMMA_LANGS = ("ru",)
MAX_EXTRA = 4
SHORT_ALIAS = 4            # aliases with fewer normalised characters match whole words only
APOSTROPHES = "'’ʼ`´‘ʹ"
_YEAR = re.compile(r"(?<![0-9])([0-9]{4})(?![0-9])")


# ------------------------------------------------------------------ normalisation
def _is_word(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"


def norm(s: Optional[str], lang: Optional[str] = None) -> str:
    """NFKC, lowercase, digits to ASCII, punctuation to space (tr: apostrophes deleted, ı folded to i), spaces
    collapsed."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s).lower().replace("\u0307", "")
    tr = lang == "tr"
    if tr:              # Turkish case pairs are I/ı and İ/i: fold dotless ı so that KIRMIZI, Kırmızı, kirmizi all match
        s = s.replace("ı", "i")
    out = []
    for ch in s:
        if tr and ch in APOSTROPHES:
            continue
        d = unicodedata.decimal(ch, None)
        if d is not None:
            out.append(str(d))
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("P") or (ch in APOSTROPHES):
            out.append(" ")
        elif cat.startswith("Z") or ch.isspace() or cat == "Cc":
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


# ------------------------------------------------------------------ matchers (all return (start, end) or None)
def _ws_match(text: str, lab: str, max_extra: int = MAX_EXTRA) -> Optional[Tuple[int, int]]:
    """Label at the start of a word, then at most max_extra more word characters before the word ends."""
    if not lab:
        return None
    i = text.find(lab)
    while i >= 0:
        if i == 0 or not _is_word(text[i - 1]):
            j = i + len(lab)
            k = j
            while k < len(text) and _is_word(text[k]):
                k += 1
            if k - j <= max_extra:
                return i, k
        i = text.find(lab, i + 1)
    return None


def _sub_match(text: str, lab: str) -> Optional[Tuple[int, int]]:
    i = text.find(lab) if lab else -1
    return (i, i + len(lab)) if i >= 0 else None


_MORPH = None


def _morph():
    global _MORPH
    if _MORPH is None:
        try:
            import pymorphy3
            _MORPH = pymorphy3.MorphAnalyzer(lang="ru")
        except Exception:          # pragma: no cover - VMs have pymorphy3 (+ pymorphy3-dicts-ru)
            _MORPH = False
    return _MORPH


@lru_cache(maxsize=200000)
def _lemmas(word: str) -> frozenset:
    m = _morph()
    w = word.replace("ё", "е")
    if not m:
        return frozenset([w])
    return frozenset({w} | {p.normal_form.replace("ё", "е") for p in m.parse(word)})


def _tokens(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _lemma_match(text: str, lab: str) -> Optional[Tuple[int, int]]:
    tt, lt = _tokens(text), [w for w, _, _ in _tokens(lab)]
    if not lt:
        return None
    if _morph() is False:          # no pymorphy3: fall back to the word-start rule (logged by the caller's notes)
        return _ws_match(text, lab)
    ll = [_lemmas(w) for w in lt]
    for i in range(len(tt) - len(lt) + 1):
        if all(tt[i + k][0] == lt[k] or (_lemmas(tt[i + k][0]) & ll[k]) for k in range(len(lt))):
            return tt[i][1], tt[i + len(lt) - 1][2]
    return None


def match(text_norm: str, label_norm: str, label_lang: str, whole_word: bool = False) -> Optional[Tuple[int, int]]:
    """Span of the first match of an already-normalised label in an already-normalised answer."""
    if not label_norm:
        return None
    if label_lang in SUBSTRING_LANGS:
        return _sub_match(text_norm, label_norm)
    if whole_word:
        return _ws_match(text_norm, label_norm, 0)
    if label_lang in LEMMA_LANGS:
        return _lemma_match(text_norm, label_norm)
    return _ws_match(text_norm, label_norm)


# ------------------------------------------------------------------ assets access (tolerant of the study Assets)
def label_langs(assets, pool: str, sem: str) -> List[str]:
    try:
        return list(assets.labels[pool][sem].keys())
    except Exception:
        return []


def _aliases(assets, pool: str, sem: str, lang: str) -> List[str]:
    try:
        return [a for a in assets.aliases(pool, sem, lang) if a]
    except Exception:
        return []


def _canonical(assets, pool: str, sem: str, lang: str) -> Optional[str]:
    try:
        return assets.canonical(pool, sem, lang)
    except Exception:
        return None


def _translit(assets, pool: str, sem: str, en_label: Optional[str], lang: str) -> List[str]:
    """Precomputed ICU transliterations into lang's script: of every English label/alias (translit_aliases) when the
    assets have them, else of the canonical English label; [] when none is precomputed."""
    if not en_label:
        return []
    if hasattr(assets, "translit_aliases"):
        try:
            return [t for t in assets.translit_aliases(pool, sem, lang) if t]
        except Exception:
            pass
    if hasattr(assets, "translit_label"):
        try:
            t = assets.translit_label(en_label, lang)
            return [t] if t else []
        except Exception:
            return []
    return []


def forms(assets, pool: str, sem: str, answer_lang: str,
          third_langs: Optional[Sequence[str]] = None) -> List[Tuple[str, str, str, bool]]:
    """[(form, label_lang, label, whole_word)] for one pool value. form in target | english | translit | third.
    Guards: in word languages, a target alias (not the canonical label) and any English / transliterated / third-
    language label shorter than 4 normalised characters match whole words only; in substring languages (zh, zh-Hant)
    one-character aliases (e.g. 日 for Japan, 红 for red) are not used (one-character canonical labels are)."""
    def short(lab, ll):
        return ll not in SUBSTRING_LANGS and len(norm(lab, answer_lang).replace(" ", "")) < SHORT_ALIAS

    out = []
    canon_t = _canonical(assets, pool, sem, answer_lang)
    for a in _aliases(assets, pool, sem, answer_lang):
        if a != canon_t and answer_lang in SUBSTRING_LANGS and len(norm(a, answer_lang)) < 2:
            continue
        out.append(("target", answer_lang, a, a != canon_t and short(a, answer_lang)))
    seen = {a for _, _, a, _ in out}
    en = _canonical(assets, pool, sem, "en")
    if answer_lang != "en" and en and en not in seen:
        out.append(("english", "en", en, short(en, "en"))); seen.add(en)
    for tl in _translit(assets, pool, sem, en, answer_lang):
        if tl not in seen:
            out.append(("translit", answer_lang, tl, short(tl, answer_lang))); seen.add(tl)
    langs = third_langs if third_langs is not None else label_langs(assets, pool, sem)
    for l in langs:
        if l in (answer_lang, "en"):
            continue
        c = _canonical(assets, pool, sem, l)
        if c and c not in seen:
            out.append(("third", l, c, short(c, l))); seen.add(c)
    return out


# ------------------------------------------------------------------ judge v2
def judge_v2(output: Optional[str], gold: str, pool_sems: Sequence[str], assets, pool: str, lang: str,
             answer_lang: Optional[str] = None, third_langs: Optional[Sequence[str]] = None) -> Dict:
    """{"cat": one of CATS, "value": first value mentioned (EN key) or None, "form": target|english|translit|third|
    year|None, "n_values": distinct pool values mentioned, "correct": cat == right-target}.
    lang = the question language (kept for the record); answer_lang = the language the answer is judged in
    (default lang; F2 passes "en")."""
    al = answer_lang or lang
    text = norm(output, al)
    res = {"cat": "other-or-empty", "value": None, "form": None, "n_values": 0, "correct": False}
    if not text:
        return res
    if pool == "years":
        found = [(m.start(), m.group(1)) for m in _YEAR.finditer(text) if m.group(1) in set(pool_sems)]
        if not found:
            return res
        v = found[0][1]
        res.update(value=v, form="year", n_values=len({y for _, y in found}),
                   cat="right-target" if v == gold else "wrong-value")
        res["correct"] = res["cat"] == "right-target"
        return res
    hits: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for s in pool_sems:
        for form, ll, lab, whole in forms(assets, pool, s, al, third_langs):
            sp = match(text, norm(lab, al), ll, whole)
            if sp is None:
                continue
            cur = hits.setdefault(s, {})
            if form not in cur or sp[0] < cur[form][0]:
                cur[form] = sp
    if not hits:
        return res
    first = min(hits, key=lambda s: (min(sp[0] for sp in hits[s].values()),
                                     -max(sp[1] - sp[0] for sp in hits[s].values()), list(pool_sems).index(s)))
    res.update(value=first, n_values=len(hits))
    if first != gold:
        res.update(cat="wrong-value", form=min(hits[first], key=lambda f: hits[first][f][0]))
    else:
        got = hits[first]
        for form, cat in (("target", "right-target"), ("english", "right-English"), ("translit", "right-other-form"),
                          ("third", "right-other-form")):
            if form in got:
                res.update(cat=cat, form=form)
                break
    res["correct"] = res["cat"] == "right-target"
    return res


def judge_v1(output: str, gold: str, pool_sems: List[str], assets, pool: str, lang: str) -> str:
    """The Phase 1 strict judge (xl.evaluate.judge): correct | wrong | missing | english_correct | ambiguous."""
    from xl.evaluate import judge
    return judge(output, gold, pool_sems, assets, pool, lang)


def category_counts(cats: Iterable[str]) -> Dict[str, int]:
    out = {c: 0 for c in CATS}
    for c in cats:
        out[c] = out.get(c, 0) + 1
    return out
