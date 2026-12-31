"""Study v4 metrics (§3 R, E, L, S; §4 derived; §9 H2, H20, H21, Holm).

Conventions
- Every value is a fraction (0-1), not points.
- Aggregation, as Phase 1 (xl.metrics): templates within fact -> facts within entity -> mean over entities.
- Paired: a (fact, template, q_lang, fmt, condition) counts only if the world-A row and the world-B row are both
  correct. The world-A rows come from the world-A model and the world-B rows from the world-B model; pass them
  concatenated in one list (they are joined here on fact_id / template / q_lang / fmt / condition).
- CIs: entity-clustered percentile bootstrap, 2,000 draws, seed 270129. Every statistic computed in one
  boot_stats() call uses the same entity draws (paired method differences); with the same seed and the same entity
  universe two calls also draw the same indices. For one table and the same entities the draws equal
  xl.metrics.boot_mean's.
- Bootstrap p-values: (count + 1) / (draws + 1), count = draws on the wrong side of the null (one-sided) or twice the
  smaller tail (two-sided).
- Chance: a uniform-random scorer, 10,000 simulations on the same rows: each row is right with probability
  row["chance_p"] (1/K for ranking over K candidates, 1/n for n shown options, 1/4 for yes/no (two signs), 0 for free
  generation), drawn independently for the world-A and world-B rows, aggregated exactly like the real score.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

SEED = 270129
DRAWS = 2000
CHANCE_SIMS = 10000
CHANCE_SEED = 270129
JOIN = ("fact_id", "template", "q_lang", "fmt", "condition")

try:                                   # agent A's table; the fallback is the §2 definition
    from .langs import ANSWER_CLASS     # type: ignore
except Exception:                      # pragma: no cover
    ANSWER_CLASS = {"founding_year": "number", "hq_country": "proper", "founding_city": "proper",
                    "sport": "common", "logo_color": "common", "mascot": "common"}


# ------------------------------------------------------------------ joins and per-fact values
def _jkey(r: dict) -> tuple:
    return tuple(r.get(k, 0 if k == "template" else None) for k in JOIN)


def _cluster(r: dict, cluster: str) -> str:
    return r.get(cluster) if r.get(cluster) is not None else r["fact_id"]


def select(rows: Iterable[dict], **eq) -> List[dict]:
    """Rows whose fields equal the given values (a tuple/list/set value means 'any of')."""
    out = []
    for r in rows:
        ok = True
        for k, v in eq.items():
            if isinstance(v, (tuple, list, set, frozenset)):
                ok = r.get(k) in v
            else:
                ok = r.get(k) == v
            if not ok:
                break
        if ok:
            out.append(r)
    return out


def pair_rows(rows: Iterable[dict], changed: Optional[bool] = True) -> List[Tuple[dict, dict]]:
    """(world-A row, world-B row) per join key; raises on duplicates or an incomplete A/B join."""
    A, B = {}, {}
    for r in rows:
        if changed is not None and bool(r.get("changed")) != changed:
            continue
        d = A if r["world"] == "A" else B if r["world"] == "B" else None
        if d is None:
            continue
        k = _jkey(r)
        if k in d:
            raise ValueError(f"duplicate row for {k} world {r['world']}")
        d[k] = r
    if set(A) != set(B):
        miss = sorted(set(A) ^ set(B), key=str)[:5]
        raise ValueError(f"incomplete A/B join ({len(set(A) ^ set(B))} keys), e.g. {miss}")
    return [(A[k], B[k]) for k in sorted(A, key=str)]


def _val(r: dict, key: str) -> Optional[float]:
    v = r.get(key)
    if v is None:
        return None
    return float(v)


def fact_values(rows: Iterable[dict], key: str = "correct", changed: Optional[bool] = True, kind: str = "paired",
                cluster: str = "entity") -> Dict[str, Tuple[str, float]]:
    """fact_id -> (cluster, value in [0,1]): mean over templates (and q_lang/fmt if several are passed).
    kind: paired | acc_A | acc_B | acc (mean of the two worlds) | any (each row on its own, no pairing)."""
    per, ent = defaultdict(list), {}
    if kind == "any":
        for r in rows:
            if changed is not None and bool(r.get("changed")) != changed:
                continue
            v = _val(r, key)
            if v is None:
                continue
            per[r["fact_id"]].append(v); ent[r["fact_id"]] = _cluster(r, cluster)
    else:
        for a, b in pair_rows(rows, changed):
            va, vb = _val(a, key), _val(b, key)
            if va is None or vb is None:
                continue
            v = {"paired": va * vb, "acc_A": va, "acc_B": vb, "acc": (va + vb) / 2}[kind]
            per[a["fact_id"]].append(v); ent[a["fact_id"]] = _cluster(a, cluster)
    return {f: (ent[f], float(np.mean(v))) for f, v in per.items()}


def entity_means(fv: Dict[str, Tuple[str, float]]) -> Dict[str, float]:
    e = defaultdict(list)
    for _, (c, v) in fv.items():
        e[c].append(v)
    return {k: float(np.mean(v)) for k, v in e.items()}


def table(rows: Iterable[dict], key: str = "correct", changed: Optional[bool] = True, kind: str = "paired",
          cluster: str = "entity") -> Dict[str, float]:
    """Per-entity values (the unit every bootstrap resamples)."""
    return entity_means(fact_values(rows, key, changed, kind, cluster))


def accuracy(rows: Iterable[dict], key: str = "correct", changed: Optional[bool] = True, kind: str = "paired",
             cluster: str = "entity") -> float:
    em = table(rows, key, changed, kind, cluster)
    return float(np.mean(list(em.values()))) if em else float("nan")


# ------------------------------------------------------------------ bootstrap core
def draws_idx(n: int, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """(draws, n) entity indices; identical to xl.metrics.boot_mean's draws."""
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def _pvals(s: np.ndarray, null: float = 0.0) -> Dict[str, float]:
    s = s[np.isfinite(s)]
    D = len(s)
    if D == 0:
        return {"p_greater": float("nan"), "p_less": float("nan"), "p_two": float("nan")}
    le, ge = int((s <= null).sum()), int((s >= null).sum())
    return {"p_greater": (le + 1) / (D + 1), "p_less": (ge + 1) / (D + 1),
            "p_two": min(1.0, 2 * (min(le, ge) + 1) / (D + 1))}


def boot_stats(tables: Dict[str, Dict[str, float]], stats: Dict[str, Callable[[Dict[str, float]], float]],
               draws: int = DRAWS, seed: int = SEED, universe: str = "intersection", keep: bool = False) -> Dict:
    """Entity-clustered bootstrap of several statistics on the SAME draws.
    tables: name -> {entity: value}; stats: name -> fn(means) where means = {table name: mean over the (resampled)
    entities that have a value in that table}. universe: intersection (entities in every table) or union (missing
    values are skipped per table, the draw is shared). Returns {stat: {est, lo, hi, p_*, n_entities}}."""
    names = list(tables)
    if universe == "intersection":
        ents = sorted(set.intersection(*[set(t) for t in tables.values()])) if tables else []
    else:
        ents = sorted(set().union(*[set(t) for t in tables.values()])) if tables else []
    n = len(ents)
    if n == 0:
        nan = {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_entities": 0,
               "p_greater": float("nan"), "p_less": float("nan"), "p_two": float("nan")}
        return {k: dict(nan) for k in stats}
    V = np.zeros((len(names), n)); M = np.zeros((len(names), n))
    for i, t in enumerate(names):
        for j, e in enumerate(ents):
            if e in tables[t] and tables[t][e] is not None and np.isfinite(tables[t][e]):
                V[i, j] = tables[t][e]; M[i, j] = 1.0
    idx = draws_idx(n, draws, seed)
    W = np.zeros((draws, n))
    rows_ = np.repeat(np.arange(draws), n)
    np.add.at(W, (rows_, idx.ravel()), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ V.T) / (W @ M.T)                         # (draws, tables)
        full = (V.sum(1) / M.sum(1))
    out = {}
    for sname, fn in stats.items():
        est = _safe(fn, {t: float(full[i]) for i, t in enumerate(names)})
        s = np.array([_safe(fn, {t: float(bs[d, i]) for i, t in enumerate(names)}) for d in range(draws)])
        fin = s[np.isfinite(s)]
        r = {"est": est, "lo": float(np.percentile(fin, 2.5)) if len(fin) else float("nan"),
             "hi": float(np.percentile(fin, 97.5)) if len(fin) else float("nan"), "n_entities": n,
             "n_finite_draws": int(len(fin))}
        r.update(_pvals(s))
        if keep:
            r["samples"] = s
        out[sname] = r
    return out


def _safe(fn, m):
    try:
        v = float(fn(m))
    except (ZeroDivisionError, FloatingPointError, KeyError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def boot_mean(em: Dict[str, float], draws: int = DRAWS, seed: int = SEED) -> Dict:
    return boot_stats({"x": em}, {"mean": lambda m: m["x"]}, draws, seed)["mean"]


def boot_two_sample(tx: Dict[str, float], ty: Dict[str, float], fn: Callable[[float, float], float] = lambda x, y: x - y,
                    draws: int = DRAWS, seed: int = SEED) -> Dict:
    """Two independent cluster sets (e.g. taught entities vs native mLAMA items): each resampled on its own draws
    from one generator; statistic fn(mean_x, mean_y)."""
    kx, ky = sorted(tx), sorted(ty)
    if not kx or not ky:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_x": len(kx), "n_y": len(ky)}
    x, y = np.array([tx[k] for k in kx]), np.array([ty[k] for k in ky])
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), size=(draws, len(x)))
    iy = rng.integers(0, len(y), size=(draws, len(y)))
    s = np.array([fn(a, b) for a, b in zip(x[ix].mean(1), y[iy].mean(1))])
    r = {"est": float(fn(x.mean(), y.mean())), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5)),
         "n_x": len(kx), "n_y": len(ky)}
    r.update(_pvals(s))
    return r


# ------------------------------------------------------------------ chance
def _p_key(key: str) -> str:
    return "chance_p" + key[len("correct"):] if key.startswith("correct") else "chance_p"


def chance(rows: Iterable[dict], key: str = "correct", changed: Optional[bool] = True, kind: str = "paired",
           sims: int = CHANCE_SIMS, seed: int = CHANCE_SEED, cluster: str = "entity", p_key: Optional[str] = None,
           return_exact: bool = False):
    """Accuracy of a uniform-random scorer on the same rows (10,000 simulations), aggregated like `accuracy`.
    Each row is right with probability row[p_key] (default chance_p, or chance_p<suffix> for correct<suffix>).
    return_exact: also return the analytic expectation (a check on the simulation)."""
    pk = p_key or _p_key(key)
    if kind == "any":
        units = [((r,), r["fact_id"], _cluster(r, cluster)) for r in rows
                 if (changed is None or bool(r.get("changed")) == changed) and r.get(key) is not None]
    else:
        units = [((a, b), a["fact_id"], _cluster(a, cluster)) for a, b in pair_rows(rows, changed)
                 if a.get(key) is not None and b.get(key) is not None]
    if not units:
        return (float("nan"), float("nan")) if return_exact else float("nan")
    # weights: unit -> fact (1/n units of fact) -> entity (1/n facts) -> overall (1/n entities)
    nf = defaultdict(int); fe = {}
    for _, f, e in units:
        nf[f] += 1; fe[f] = e
    ne = defaultdict(int)
    for f, e in fe.items():
        ne[e] += 1
    E = len(ne)
    w = np.array([1.0 / nf[f] / ne[e] / E for _, f, e in units])
    P = np.array([[float(r.get(pk, 0.0) or 0.0) for r in rs] for rs, _, _ in units])   # (U, 1|2)
    if kind == "paired":
        exact_unit = P.prod(1)
    elif kind == "acc_A":
        exact_unit = P[:, 0]
    elif kind == "acc_B":
        exact_unit = P[:, 1]
    elif kind == "acc":
        exact_unit = P.mean(1)
    else:
        exact_unit = P[:, 0]
    exact = float((w * exact_unit).sum())
    rng = np.random.default_rng(seed)
    out, chunk, done = [], 500, 0
    while done < sims:
        c = min(chunk, sims - done)
        hit = rng.random((c,) + P.shape) < P[None]
        if kind == "paired":
            u = hit.all(-1)
        elif kind == "acc_A":
            u = hit[..., 0]
        elif kind == "acc_B":
            u = hit[..., 1]
        elif kind == "acc":
            u = hit.mean(-1)
        else:
            u = hit[..., 0]
        out.append(u.astype(float) @ w)
        done += c
    sim = float(np.concatenate(out).mean())
    return (sim, exact) if return_exact else sim


def chance_by_lang(rows: Iterable[dict], key: str = "correct", changed: Optional[bool] = True, kind: str = "paired",
                   **kw) -> Dict[str, float]:
    by = defaultdict(list)
    for r in rows:
        by[r["q_lang"]].append(r)
    return {l: chance(v, key, changed, kind, **kw) for l, v in sorted(by.items())}


def chance_corrected(acc: float, ch: float) -> float:
    return (acc - ch) / (1.0 - ch) if ch < 1 else float("nan")


def cc_accuracy(rows: List[dict], key: str = "correct", changed: Optional[bool] = True, kind: str = "paired",
                ch: Optional[float] = None, draws: int = DRAWS, seed: int = SEED) -> Dict:
    """Chance-corrected accuracy with its entity-bootstrap CI (chance is a constant of the rows)."""
    ch = chance(rows, key, changed, kind) if ch is None else ch
    r = boot_stats({"acc": table(rows, key, changed, kind)},
                   {"cc": lambda m: chance_corrected(m["acc"], ch), "acc": lambda m: m["acc"]}, draws, seed)
    r["cc"]["chance"] = ch
    return r


def teacher_normalised(rows: List[dict], teacher_rows: List[dict], key: str = "correct",
                       changed: Optional[bool] = True, kind: str = "paired", ch: Optional[float] = None,
                       ch_teacher: Optional[float] = None, draws: int = DRAWS, seed: int = SEED) -> Dict:
    """cc(acc model) / cc(acc teacher), same language and format; one draw set for both."""
    ch = chance(rows, key, changed, kind) if ch is None else ch
    cht = chance(teacher_rows, key, changed, kind) if ch_teacher is None else ch_teacher
    t = {"m": table(rows, key, changed, kind), "t": table(teacher_rows, key, changed, kind)}
    res = boot_stats(t, {"tn": lambda m: chance_corrected(m["m"], ch) / chance_corrected(m["t"], cht),
                         "cc": lambda m: chance_corrected(m["m"], ch),
                         "cc_teacher": lambda m: chance_corrected(m["t"], cht)}, draws, seed)
    res["tn"].update(chance=ch, chance_teacher=cht)
    return res


# ------------------------------------------------------------------ effect share (§3 E)
LAM = {"l": ("lp_gold_l", "lp_other_l"), "en": ("lp_gold_en", "lp_other_en"), "row": ("lp_gold", "lp_other")}


def delta_values(rows: Iterable[dict], lam: str = "l", cluster: str = "entity") -> Dict[str, Tuple[str, float]]:
    """fact_id -> (cluster, mean over templates of Δ), changed facts only.
    s = log P(a|q) - log P(b|q) with a = answer_A, b = answer_B (labels in λ); Δ = s(A model) - s(B model).
    With world-A row (gold a) and world-B row (gold b): Δ = (gold - other)_A + (gold - other)_B."""
    g, o = LAM[lam]
    per, ent = defaultdict(list), {}
    for a, b in pair_rows(rows, True):
        if None in (a.get(g), a.get(o), b.get(g), b.get(o)):
            continue
        per[a["fact_id"]].append((a[g] - a[o]) + (b[g] - b[o]))
        ent[a["fact_id"]] = _cluster(a, cluster)
    return {f: (ent[f], float(np.mean(v))) for f, v in per.items()}


def effect_shares(rows: List[dict], lang: str, fmt: str = "F3", condition: str = "closed", ref_lang: str = "en",
                  draws: int = DRAWS, seed: int = SEED) -> Dict:
    """found = ES(ℓ, EN), said = ES(ℓ, ℓ), unsaid = found - said; ES(ℓ, λ) = mean Δ(ℓ, λ) / mean Δ(EN, EN), over the
    same facts (intersection of entities). rows: ranking rows of both worlds (A-model + B-model), all languages."""
    base = select(rows, fmt=fmt, condition=condition)
    rl, re_ = select(base, q_lang=lang), select(base, q_lang=ref_lang)
    t = {"l_l": entity_means(delta_values(rl, "l")), "l_en": entity_means(delta_values(rl, "en")),
         "en_en": entity_means(delta_values(re_, "l"))}
    res = boot_stats(t, {"said": lambda m: m["l_l"] / m["en_en"], "found": lambda m: m["l_en"] / m["en_en"],
                         "unsaid": lambda m: (m["l_en"] - m["l_l"]) / m["en_en"],
                         "delta_l_l": lambda m: m["l_l"], "delta_l_en": lambda m: m["l_en"],
                         "delta_en_en": lambda m: m["en_en"]}, draws, seed)
    return res


# ------------------------------------------------------------------ LPI (§3 L, H2)
def lpi_values(rows: Iterable[dict], differ_only: bool = True, cluster: str = "entity") -> Dict[tuple, Tuple[str, float]]:
    """(fact_id, template, q_lang, world, fmt, condition) -> (cluster, LPI = log P(target label) - log P(EN label)),
    for the gold value; only non-EN rows whose gold has different target and English labels (differ_only)."""
    out = {}
    for r in rows:
        if r.get("q_lang") == "en" or r.get("lp_gold_l") is None or r.get("lp_gold_en") is None:
            continue
        if differ_only and r.get("same_label"):
            continue
        out[_jkey(r) + (r.get("world"),)] = (_cluster(r, cluster), float(r["lp_gold_l"] - r["lp_gold_en"]))
    return out


def _mean_by_cluster(d: Dict) -> Dict[str, float]:
    # templates/facts within cluster: average per fact first, then per cluster (same aggregation as accuracy)
    per_fact = defaultdict(list); fc = {}
    for k, (c, v) in d.items():
        per_fact[k[0]].append(v); fc[k[0]] = c
    return entity_means({f: (fc[f], float(np.mean(v))) for f, v in per_fact.items()})


def lpi(rows: List[dict], differ_only: bool = True, cluster: str = "entity", draws: int = DRAWS, seed: int = SEED) -> Dict:
    return boot_mean(_mean_by_cluster(lpi_values(rows, differ_only, cluster)), draws, seed)


def delta_lpi_table(trained: List[dict], parent: List[dict], differ_only: bool = True,
                    cluster: str = "entity") -> Dict[str, float]:
    """Per-cluster mean of LPI(trained) - LPI(parent) on the same items (joined on fact/template/q_lang/world)."""
    t, p = lpi_values(trained, differ_only, cluster), lpi_values(parent, differ_only, cluster)
    common = set(t) & set(p)
    return _mean_by_cluster({k: (t[k][0], t[k][1] - p[k][1]) for k in common})


def delta_lpi(trained: List[dict], parent: List[dict], differ_only: bool = True, cluster: str = "entity",
              draws: int = DRAWS, seed: int = SEED) -> Dict:
    return boot_mean(delta_lpi_table(trained, parent, differ_only, cluster), draws, seed)


def fact_specific_pull(taught_trained: List[dict], taught_parent: List[dict], native_trained: List[dict],
                       native_parent: List[dict], native_cluster: str = "fact_id", draws: int = DRAWS,
                       seed: int = SEED) -> Dict:
    """H2: ΔLPI(taught) - ΔLPI(native); taught clustered by entity, native (mLAMA) by item; two-sample bootstrap.
    Also returns both ΔLPIs with their own CIs."""
    tt = delta_lpi_table(taught_trained, taught_parent, True, "entity")
    tn = delta_lpi_table(native_trained, native_parent, True, native_cluster)
    return {"pull": boot_two_sample(tt, tn, lambda x, y: x - y, draws, seed),
            "dlpi_taught": boot_mean(tt, draws, seed), "dlpi_native": boot_mean(tn, draws, seed)}


def lpi_by_value(rows: List[dict], differ_only: bool = True) -> Dict[str, float]:
    """Mean LPI per gold value (EN key, lowercased): the matched native reference."""
    by = defaultdict(list)
    for r in rows:
        if r.get("q_lang") == "en" or r.get("lp_gold_l") is None or r.get("lp_gold_en") is None:
            continue
        if differ_only and r.get("same_label"):
            continue
        by[str(r["gold"]).lower()].append(r["lp_gold_l"] - r["lp_gold_en"])
    return {k: float(np.mean(v)) for k, v in by.items()}


def matched_native_reference(taught: List[dict], native: List[dict], differ_only: bool = True) -> Dict:
    """LPI of taught items vs native items with the same answer value, over the values both have."""
    t, n = lpi_by_value(taught, differ_only), lpi_by_value(native, differ_only)
    common = sorted(set(t) & set(n))
    return {"values": common, "taught": float(np.mean([t[v] for v in common])) if common else float("nan"),
            "native": float(np.mean([n[v] for v in common])) if common else float("nan"), "n_values": len(common)}


def category_shares(rows: Iterable[dict], cat_key: str = "cat") -> Dict[str, float]:
    """Share of each judge category (output-language share of F1 answers: right-English vs right-target ...)."""
    rows = [r for r in rows if r.get(cat_key)]
    out = defaultdict(float)
    for r in rows:
        out[r[cat_key]] += 1.0 / len(rows)
    out = dict(out)
    tgt, en = out.get("right-target", 0.0), out.get("right-English", 0.0)
    out["en_share_of_right"] = en / (tgt + en) if tgt + en > 0 else float("nan")
    return out


def share_diff(after: List[dict], before: List[dict], cat: str = "right-English", cat_key: str = "cat",
               cluster: str = "entity", draws: int = DRAWS, seed: int = SEED) -> Dict:
    """Change in the share of a judge category (after - before training), same items, cluster bootstrap."""
    def tab(rows):
        return table([{**r, "_is": float(r.get(cat_key) == cat)} for r in rows], "_is", None, "any", cluster)
    return boot_stats({"a": tab(after), "b": tab(before)}, {"diff": lambda m: m["a"] - m["b"],
                                                           "after": lambda m: m["a"], "before": lambda m: m["b"]},
                      draws, seed)


# ------------------------------------------------------------------ recognition minus recall (H21)
def rmr_index(rows: List[dict], lang: str, recog: str = "F7", recall: str = "F1", ref_lang: str = "en",
              condition: str = "closed", key: str = "correct", recog_kind: str = "paired", recall_kind: str = "paired",
              draws: int = DRAWS, seed: int = SEED) -> Dict:
    """(F7 share of EN) - (F1 share of EN); share of EN = cc acc in ℓ / cc acc in EN, same model (changed facts).
    Chance per (format, language) from the rows (F1 rows carry chance_p = 0). recall_kind="any" when F1 was run on
    the world-A model only (pass only those rows)."""
    sub, kinds = {}, {}
    for name, fmt, l, kd in (("rec_l", recog, lang, recog_kind), ("rec_en", recog, ref_lang, recog_kind),
                             ("cal_l", recall, lang, recall_kind), ("cal_en", recall, ref_lang, recall_kind)):
        sub[name] = select(rows, fmt=fmt, q_lang=l, condition=condition)
        kinds[name] = kd
    ch = {k: chance(v, key, True, kinds[k]) for k, v in sub.items()}
    t = {k: table(v, key, True, kinds[k]) for k, v in sub.items()}

    def share(m, a, b):
        return chance_corrected(m[a], ch[a]) / chance_corrected(m[b], ch[b])
    res = boot_stats(t, {"rmr": lambda m: share(m, "rec_l", "rec_en") - share(m, "cal_l", "cal_en"),
                         "recognition_share": lambda m: share(m, "rec_l", "rec_en"),
                         "recall_share": lambda m: share(m, "cal_l", "cal_en")}, draws, seed)
    res["rmr"]["chance"] = ch
    return res


# ------------------------------------------------------------------ two barriers (H20)
def answer_class(r: dict) -> str:
    return ANSWER_CLASS.get(r["relation"], "other")


def two_barrier(rows: List[dict], teacher_rows: List[dict], lang: str, fmt: str = "F3", ref_lang: str = "en",
                key: str = "correct", draws: int = DRAWS, seed: int = SEED) -> Dict:
    """Accuracy version. reading gap = tn(EN) - tn(ℓ) on year items (answer class number); saying gap = the extra
    gap on word items (proper + common): [tn(EN) - tn(ℓ)]_words - reading gap. tn = teacher-normalised (same
    language, format, class). Entities: union (not every entity has a year fact), one draw set."""
    def part(rs, l, cls, cond):
        return [r for r in rs if r.get("fmt") == fmt and r.get("q_lang") == l and r.get("condition", "closed") == cond
                and ((answer_class(r) == "number") == (cls == "year"))]
    parts = {}
    for l in (ref_lang, lang):
        for cls in ("year", "word"):
            parts[f"m_{l}_{cls}"] = part(rows, l, cls, "closed")
            parts[f"t_{l}_{cls}"] = part(teacher_rows, l, cls, "teacher") or part(teacher_rows, l, cls, "closed")
    ch = {k: chance(v, key) for k, v in parts.items()}
    t = {k: table(v, key) for k, v in parts.items()}

    def tn(m, l, cls):
        return chance_corrected(m[f"m_{l}_{cls}"], ch[f"m_{l}_{cls}"]) / \
            chance_corrected(m[f"t_{l}_{cls}"], ch[f"t_{l}_{cls}"])

    def reading(m):
        return tn(m, ref_lang, "year") - tn(m, lang, "year")

    def word_gap(m):
        return tn(m, ref_lang, "word") - tn(m, lang, "word")
    return boot_stats(t, {"reading_gap": reading, "saying_gap": lambda m: word_gap(m) - reading(m),
                          "word_gap": word_gap}, draws, seed, universe="union")


def two_barrier_effect(rows: List[dict], lang: str, fmt: str = "F3", condition: str = "closed", ref_lang: str = "en",
                       draws: int = DRAWS, seed: int = SEED) -> Dict:
    """Effect-share version: reading gap = 1 - ES_year(ℓ, ℓ); saying gap = (1 - ES_word(ℓ, ℓ)) - reading gap
    (ES(EN, EN) = 1 by definition). Union of entities, one draw set."""
    base = select(rows, fmt=fmt, condition=condition)
    t = {}
    for l, nm in ((lang, "l"), (ref_lang, "en")):
        for cls in ("year", "word"):
            sub = [r for r in base if r["q_lang"] == l and ((answer_class(r) == "number") == (cls == "year"))]
            t[f"{nm}_{cls}"] = entity_means(delta_values(sub, "l"))
    return boot_stats(t, {"reading_gap": lambda m: 1 - m["l_year"] / m["en_year"],
                          "saying_gap": lambda m: (m["l_year"] / m["en_year"]) - (m["l_word"] / m["en_word"])},
                      draws, seed, universe="union")


# ------------------------------------------------------------------ breakdowns, method differences, Holm
def breakdown(rows: List[dict], fn: Callable[[List[dict]], object], by: str = "relation") -> Dict[str, object]:
    """fn(rows of one group) per relation (by="relation") or answer class (by="answer_class")."""
    g = defaultdict(list)
    for r in rows:
        g[answer_class(r) if by == "answer_class" else r.get(by)].append(r)
    return {k: fn(v) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


def method_differences(rows_by_method: Dict[str, List[dict]], ref: str, key: str = "correct",
                       changed: Optional[bool] = True, kind: str = "paired", draws: int = DRAWS,
                       seed: int = SEED) -> Dict:
    """Each method's accuracy and (method - ref), all on the same entity draws (intersection of entities)."""
    t = {m: table(r, key, changed, kind) for m, r in rows_by_method.items()}
    stats = {f"acc:{m}": (lambda mm, m=m: mm[m]) for m in t}
    stats.update({f"diff:{m}-{ref}": (lambda mm, m=m: mm[m] - mm[ref]) for m in t if m != ref})
    return boot_stats(t, stats, draws, seed)


def holm(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict]:
    """Holm step-down: adjusted p = max over earlier ranks of (m - i) * p_(i), capped at 1."""
    items = sorted(((k, p) for k, p in pvals.items()), key=lambda kv: (np.inf if kv[1] is None or not np.isfinite(kv[1])
                                                                        else kv[1], kv[0]))
    m = len(items)
    out, run, stop = {}, 0.0, False
    for i, (k, p) in enumerate(items):
        pv = 1.0 if p is None or not np.isfinite(p) else float(p)
        run = max(run, min(1.0, (m - i) * pv))
        rej = (not stop) and pv <= alpha / (m - i)
        if not rej:
            stop = True
        out[k] = {"p": p, "p_adj": run, "reject": rej}
    return out
