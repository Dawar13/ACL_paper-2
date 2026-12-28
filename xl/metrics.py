"""Paired counterfactual accuracy, transfer gaps and entity-clustered bootstrap.

C_i (changed fact i) = mean over templates of 1[pred_A == gold_A] * 1[pred_B == gold_B].
Aggregation: templates within fact -> facts within entity -> mean over entities. All method/language
contrasts are paired on identical entities; intervals resample whole entities."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config as C


def _by_key(rows):
    d = {}
    for r in rows:
        d[(r["fact_id"], r["template"], r["world"])] = r
    return d


def fact_values(rows: List[dict], changed: Optional[bool] = True, kind: str = "paired", norm: bool = False) -> Dict:
    """fact_id -> (entity, value in [0,1]). kind: paired | acc_A | acc_B | acc (mean of worlds) | flip."""
    key = "correct_norm" if norm else "correct"
    d = _by_key(rows)
    per = defaultdict(list)
    ent = {}
    for (fid, t, w), r in d.items():
        if w != "A":
            continue
        if changed is not None and r["changed"] != changed:
            continue
        rb = d.get((fid, t, "B"))
        if rb is None:
            raise ValueError(f"missing world B row for {fid}/{t} (incomplete A/B join)")
        ent[fid] = r["entity"]
        if kind == "paired":
            v = float(r[key] and rb[key])
        elif kind == "acc_A":
            v = float(r[key])
        elif kind == "acc_B":
            v = float(rb[key])
        elif kind == "acc":
            v = (float(r[key]) + float(rb[key])) / 2
        elif kind == "flip":
            v = float(r["pred"] != rb["pred"])
        else:
            raise ValueError(kind)
        per[fid].append(v)
    return {fid: (ent[fid], float(np.mean(v))) for fid, v in per.items()}


def entity_means(fv: Dict) -> Dict[str, float]:
    e = defaultdict(list)
    for fid, (ent, v) in fv.items():
        e[ent].append(v)
    return {k: float(np.mean(v)) for k, v in e.items()}


def rate(rows, changed=True, kind="paired", norm=False) -> float:
    em = entity_means(fact_values(rows, changed, kind, norm))
    return 100 * float(np.mean(list(em.values()))) if em else float("nan")


def boot_mean(em: Dict[str, float], draws: int = C.BOOT_DRAWS_DEV, seed: int = C.BOOT_SEED) -> Dict:
    keys = sorted(em)
    x = np.array([em[k] for k in keys], dtype=float)
    if len(x) == 0:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_entities": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    m = x[idx].mean(1)
    return {"est": 100 * float(x.mean()), "lo": 100 * float(np.percentile(m, 2.5)),
            "hi": 100 * float(np.percentile(m, 97.5)), "n_entities": len(x)}


def paired_diff(rows_x: List[dict], rows_y: List[dict], changed=True, kind="paired", draws=C.BOOT_DRAWS_DEV,
                norm=False) -> Dict:
    """x - y on identical facts, entity-clustered percentile interval (points)."""
    ex = entity_means(fact_values(rows_x, changed, kind, norm))
    ey = entity_means(fact_values(rows_y, changed, kind, norm))
    common = sorted(set(ex) & set(ey))
    if len(common) != len(ex) or len(common) != len(ey):
        raise ValueError("paired_diff: the two conditions do not cover the same entities")
    return boot_mean({k: ex[k] - ey[k] for k in common}, draws)


def macro_diff(pairs: Sequence[tuple], changed=True, kind="paired", draws=C.BOOT_DRAWS_DEV) -> Dict:
    """Equal-weight mean over languages of (x - y); pairs = [(rows_x_lang, rows_y_lang), ...]."""
    per_lang = []
    for rx, ry in pairs:
        ex = entity_means(fact_values(rx, changed, kind)); ey = entity_means(fact_values(ry, changed, kind))
        per_lang.append({k: ex[k] - ey[k] for k in ex})
    common = set.intersection(*[set(p) for p in per_lang])
    return boot_mean({k: float(np.mean([p[k] for p in per_lang])) for k in common}, draws)


def summary(rows: List[dict]) -> Dict:
    return {"paired_changed": rate(rows, True, "paired"), "both_correct_unchanged": rate(rows, False, "paired"),
            "acc_A": rate(rows, None, "acc_A"), "acc_B": rate(rows, None, "acc_B"), "acc": rate(rows, None, "acc"),
            "flip_unchanged": rate(rows, False, "flip"), "paired_changed_lennorm": rate(rows, True, "paired", norm=True)}


def conditional_miss(rows_en: List[dict], rows_l: List[dict]) -> float:
    """Among changed facts correct in both English worlds (template-avg == 1), share the target misses."""
    fe = fact_values(rows_en, True, "paired"); fl = fact_values(rows_l, True, "paired")
    ok = [f for f, (_, v) in fe.items() if v == 1.0 and f in fl]
    return 100 * float(np.mean([1 - fl[f][1] for f in ok])) if ok else float("nan")


def gen_rate(rows: List[dict]) -> float:
    """Paired generation success on changed facts (one template)."""
    d = defaultdict(dict)
    for r in rows:
        if r["changed"]:
            d[r["fact_id"]][r["world"]] = r["correct"]
    v = [float(x.get("A", False) and x.get("B", False)) for x in d.values() if len(x) == 2]
    return 100 * float(np.mean(v)) if v else float("nan")


def gap_beyond_supplied(closed_en, closed_l, sup_en, sup_l, draws: int = C.BOOT_DRAWS_DEV, seed: int = C.BOOT_SEED) -> Dict:
    """Reporting only. Per entity, (closed-book EN - target paired) minus (supplied-fact EN - target paired), changed
    facts, entities present in all four conditions; entity-clustered bootstrap. How much of the closed-book transfer
    gap is beyond what the evaluation itself loses in the target language when the fact is supplied."""
    ems = [entity_means(fact_values(r, True, "paired")) for r in (closed_en, closed_l, sup_en, sup_l)]
    keys = set.intersection(*[set(e) for e in ems])
    d = {k: (ems[0][k] - ems[1][k]) - (ems[2][k] - ems[3][k]) for k in keys}
    return boot_mean(d, draws, seed)
