"""Metrics: answer normalisation, accuracy, transfer ratio, ceiling-normalised accuracy,
paired counterfactual accuracy (PCA), stability, and entity-clustered bootstrap CIs."""
from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

_DIGIT_MAPS = {}
for zero in (0x0966, 0x0660, 0x06F0, 0xFF10):  # Devanagari, Arabic-Indic, Persian, fullwidth
    for d in range(10):
        _DIGIT_MAPS[chr(zero + d)] = str(d)
_PUNCT = re.compile(r"[\s\.\,\!\?\;\:\"\'\(\)\[\]\{\}«»“”‘’„。，、！？；：「」『』（）—–\-]+")


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = "".join(_DIGIT_MAPS.get(ch, ch) for ch in s)
    s = s.casefold()
    s = _PUNCT.sub(" ", s).strip()
    return s


def match(pred: str, golds: Iterable[str], mode: str = "prefix") -> bool:
    """mode='exact': normalised equality; 'prefix': gold appears at the start of the prediction
    (generation often continues after the answer); 'contains': gold anywhere."""
    p = normalize(pred)
    for g in golds:
        g = normalize(g)
        if not g:
            continue
        if mode == "exact" and p == g:
            return True
        if mode == "prefix" and (p == g or p.startswith(g + " ") or p.startswith(g)):
            return True
        if mode == "contains" and g in p:
            return True
    return False


def accuracy(flags: Sequence[bool]) -> float:
    return sum(flags) / max(1, len(flags))


def transfer_ratio(acc_lang: float, acc_en: float) -> float:
    return acc_lang / acc_en if acc_en > 0 else float("nan")


def ceiling_normalized(acc_lang: float, ceiling_lang: float) -> float:
    """Accuracy as a share of the in-context ceiling (fact given in the target language in context)."""
    return acc_lang / ceiling_lang if ceiling_lang > 0 else float("nan")


def paired_counterfactual_accuracy(rows: List[dict]) -> float:
    """rows: dicts with keys correct_A, correct_B, changed. Credit only if BOTH worlds are right.
    Computed over changed facts."""
    ch = [r for r in rows if r["changed"]]
    return accuracy([bool(r["correct_A"] and r["correct_B"]) for r in ch])


def stability(rows: List[dict]) -> float:
    """Over unchanged facts: same (and correct) answer under both worlds."""
    un = [r for r in rows if not r["changed"]]
    return accuracy([bool(r["correct_A"] and r["correct_B"]) for r in un])


def cluster_bootstrap(rows: List[dict], stat, cluster_key: str = "entity", n: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """95% CI of stat(rows) resampling clusters (entities) with replacement."""
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        groups[r[cluster_key]].append(r)
    keys = list(groups)
    rng = random.Random(seed)
    point = stat(rows)
    vals = []
    for _ in range(n):
        sample = [x for k in (rng.choice(keys) for _ in keys) for x in groups[k]]
        vals.append(stat(sample))
    vals.sort()
    return point, vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def paired_bootstrap_diff(rows_a: List[dict], rows_b: List[dict], stat, cluster_key: str = "entity",
                          id_key: str = "fact_id", n: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """CI of stat(A) - stat(B) on the SAME facts, resampling entities (paired comparison of two methods)."""
    by_id_b = {r[id_key]: r for r in rows_b}
    pairs = [(r, by_id_b[r[id_key]]) for r in rows_a if r[id_key] in by_id_b]
    groups: Dict[str, List[Tuple[dict, dict]]] = defaultdict(list)
    for a, b in pairs:
        groups[a[cluster_key]].append((a, b))
    keys = list(groups)
    rng = random.Random(seed)
    point = stat([a for a, _ in pairs]) - stat([b for _, b in pairs])
    vals = []
    for _ in range(n):
        sample = [x for k in (rng.choice(keys) for _ in keys) for x in groups[k]]
        vals.append(stat([a for a, _ in sample]) - stat([b for _, b in sample]))
    vals.sort()
    return point, vals[int(0.025 * n)], vals[int(0.975 * n) - 1]
