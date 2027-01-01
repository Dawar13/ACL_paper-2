"""Part C (owner instruction v5 §3): the laptop analysis, recomputed from the saved per-item results.

Usage (repo root; CPU only, two threads):
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/study_results.py
      [--root ../../xl_out/study] [--out <root>/results/results.json] [--perms 10000] [--budget 220000]
      [--no-geometry] [--no-mech]

Reads (read only) every <root>/<vm>/x/runs/study/<vm>/pred/*.jsonl.gz, with the VM folders found by glob. When a
file name exists in more than one folder, the 31 Dec folders (PREFERRED_VMS) win and the other copies are listed in
meta.shadowed_files; names that exist only in a new folder (Part D: T3, T10-all, T7+HI, q15 / q14 / mistral states,
the Llama T7 P1-B state, ...) are used from there, and every cell records the folders its rows came from. It also
reads the VMs' study*.json, the merged Part G summaries (<vm>/.../<model>/G/summary.json), the Part G files under
<root>/geo*/ and <root>/repairs/repairs.json. It writes only --out (default <root>/results/results.json).
Re-run it unchanged when the Part D folders are filled: new arms, models and states come from the file names, and
the hypotheses that wait for Part D say so ("pending Part D").

Definitions are v4.2's (reports/FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md §3, §9 and the hypothesis table):
  - paired: an item counts if the world-A row (A state) and the world-B row (B state) are both right, changed facts;
    templates -> facts -> entities; entity-clustered percentile bootstrap, 2,000 draws, seed 270129
    (xl.study.metrics; `fboot` below is metrics.boot_stats vectorised, tested equal);
  - chance: a uniform scorer, 10,000 simulations (metrics.chance); breakdowns use its exact expectation;
  - chance-corrected cc = (acc - chance) / (1 - chance); teacher-normalised tn = cc(arm) / cc(teacher), same
    language, format and pairing, on the entities both have;
  - hypotheses pool the two main models and the main languages unless the table says otherwise; Holm over the 21
    primary tests (metrics.holm: a test that cannot run yet has p = None, which counts as p = 1, is sorted last and
    keeps m = 21, so every computed test is adjusted as if all 21 had run).
The row loaders below (files ... unsaid_share) are shared with scripts/study_dx.py (moved here from it).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")               # the laptop overheats: two threads unless told otherwise

import argparse  # noqa: E402
import gc  # noqa: E402
import glob  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, OrderedDict, defaultdict  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from xl.study import langs as LG  # noqa: E402
from xl.study import metrics as M  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "xl_out", "study"))
PREFERRED_VMS = ("q7-core", "l8-core", "q7-abl", "l8-abl", "c-edit")   # the 31 Dec folders win a name clash


# ------------------------------------------------------------------ shared row loaders (also used by study_dx.py)
_FILES: Dict[str, str] = {}
_SHADOWED: Dict[str, List[str]] = {}
_CACHE: Dict[str, List[dict]] = {}


def vm_of(path: str) -> str:
    return os.path.relpath(path, ROOT).split(os.sep)[0]


def files() -> Dict[str, str]:
    """name -> path of every pred file. On a name clash a 31 Dec folder (PREFERRED_VMS) wins, then the first by path
    (study_dx's original rule: setdefault over the sorted glob); the other copies go to _SHADOWED."""
    if not _FILES:
        paths = glob.glob(os.path.join(ROOT, "*", "x", "runs", "study", "*", "pred", "*.jsonl.gz"))
        for p in sorted(paths, key=lambda q: (vm_of(q) not in PREFERRED_VMS, q)):
            n = os.path.basename(p)[:-len(".jsonl.gz")]
            if n in _FILES:
                _SHADOWED.setdefault(n, []).append(p)
            else:
                _FILES[n] = p
    return _FILES


def set_root(root: str) -> None:
    """Point every loader at another results folder (tests) and clear the caches."""
    global ROOT
    ROOT = os.path.abspath(root)
    _FILES.clear(); _SHADOWED.clear(); _CACHE.clear(); _CHANCE.clear(); _RAW.clear()


def load(*names: str) -> List[dict]:
    out = []
    for n in names:
        if n not in _CACHE:
            p = files().get(n)
            _CACHE[n] = [json.loads(x) for x in gzip.open(p, "rt", encoding="utf-8")] if p else []
        out += _CACHE[n]
    return out


def results(vm: str) -> Dict:
    """The VM's results: the round snapshots (study_r<k>.json, earlier states of the run) first and study.json (the
    final state) last, so a key re-run in a later round keeps its final value (a plain sorted() put study.json first
    and let a stale snapshot win)."""
    R = {}
    fs = glob.glob(os.path.join(ROOT, vm, "x", "runs", "study", vm, "study*.json"))
    def order(p):
        b = os.path.basename(p)
        r = re.match(r"study_r(\d+)\.json$", b)
        return b == "study.json", int(r.group(1)) if r else -1, b
    for f in sorted(fs, key=order):
        R.update(json.load(open(f, encoding="utf-8")).get("results", {}))
    return R


def g_summary(m: str) -> Dict:
    vm = {"q7": "q7-core", "l8": "l8-core"}[m]
    return json.load(open(os.path.join(ROOT, vm, "x", "runs", "study", vm, m, "G", "summary.json"), encoding="utf-8"))


def arm_rows(m: str, arm: str):
    """(rows, kind, note). kind is the pairing kind the rows support."""
    if arm == "teacher":
        return load(f"{m}_bat_teacher_P1"), "paired", ""
    if arm == "T7":
        if m == "q7":
            return load("q7_bat_T7-seed2_P1A", "q7_bat_T7-seed2_P1B"), "paired", "seed 2"
        return load(f"{m}_bat_T7_P1A"), "acc_A", "world A only"
    if arm == "T7s1":
        return load(f"{m}_bat_T7_P1A"), "acc_A", "seed 1, world A only"
    if arm == "T7s2A":
        return load("q7_bat_T7-seed2_P1A"), "acc_A", "seed 2, world A only"
    rows = load(f"{m}_bat_{arm}_P1A", f"{m}_bat_{arm}_P1B")
    return rows, "paired", ""


def sel(rows, fmt, lang, **kw):
    return [r for r in rows if r.get("fmt") == fmt and r.get("q_lang") == lang
            and all(r.get(k) == v for k, v in kw.items())]


def acc(rows, kind="paired", key="correct") -> float:
    if kind == "acc_A":                      # world-A-only states: each world-A row on its own
        rows, kind = [r for r in rows if r.get("world") == "A"], "any"
    try:
        return M.accuracy(rows, key, True, kind) if rows else float("nan")
    except ValueError:
        return float("nan")


def exact_chance(rows, kind="paired") -> float:
    rr = [{**r, "_p": float(r.get("chance_p") or 0.0)} for r in rows]
    return acc(rr, kind, "_p")


def cc(a, ch):
    return (a - ch) / (1 - ch) if ch < 1 else float("nan")


def tn(m_rows, t_rows, kind="paired", t_kind="paired") -> float:
    a, t = acc(m_rows, kind), acc(t_rows, t_kind)
    ct = cc(t, exact_chance(t_rows, t_kind))
    return cc(a, exact_chance(m_rows, kind)) / ct if ct and ct > 0 else float("nan")


def boot_acc(rows, kind="paired") -> Dict:
    if kind == "acc_A":
        rows, kind = [r for r in rows if r.get("world") == "A"], "any"
    try:
        return M.boot_mean(M.table(rows, "correct", True, kind))
    except ValueError:
        return {}


def unsaid_tables(rows, kind):
    """Per-entity mean of the unsaid indicator and of the F3-failure indicator, per (fact, template, q_lang)."""
    f3 = {(a["fact_id"], a.get("template"), a["q_lang"]): (a, b) for a, b in M.pair_rows(
        [x for x in rows if x["fmt"] == "F3"], True)} if kind == "paired" else None
    out = {}
    if kind == "paired":
        f4 = {(a["fact_id"], a.get("template"), a["q_lang"]): (a, b) for a, b in M.pair_rows(
            [x for x in rows if x["fmt"] == "F4"], True)}
        for k, (a, b) in f3.items():
            if k not in f4:
                continue
            ok3 = bool(a["correct"]) and bool(b["correct"])
            ok4 = bool(f4[k][0]["correct"]) and bool(f4[k][1]["correct"])
            out[k] = (a["entity"], k[2], float(not ok3), float((not ok3) and ok4))
    else:
        r3 = {(x["fact_id"], x.get("template"), x["q_lang"]): x for x in rows
              if x["fmt"] == "F3" and x.get("changed") and x["world"] == "A"}
        r4 = {(x["fact_id"], x.get("template"), x["q_lang"]): x for x in rows
              if x["fmt"] == "F4" and x.get("changed") and x["world"] == "A"}
        for k, x in r3.items():
            if k in r4:
                ok3, ok4 = bool(x["correct"]), bool(r4[k]["correct"])
                out[k] = (x["entity"], k[2], float(not ok3), float((not ok3) and ok4))
    return out


def _uf_tables(items) -> Dict[str, Dict[str, float]]:
    """unsaid_tables items -> per-entity means of the unsaid ('u') and F3-failure ('f') indicators."""
    u, f = defaultdict(list), defaultdict(list)
    for (e, _l, fa, un) in items.values():
        f[e].append(fa); u[e].append(un)
    return {"u": {e: float(np.mean(v)) for e, v in u.items()}, "f": {e: float(np.mean(v)) for e, v in f.items()}}


def unsaid_share(items, lang) -> Dict:
    fail, uns = defaultdict(list), defaultdict(list)
    for (e, l, f, u) in items.values():
        if l == lang:
            fail[e].append(f); uns[e].append(u)
    tf = {e: float(np.mean(v)) for e, v in fail.items()}
    tu = {e: float(np.mean(v)) for e, v in uns.items()}
    if not tf or sum(tf.values()) == 0:
        return {}
    return M.boot_stats({"u": tu, "f": tf}, {"share": lambda mm: mm["u"] / mm["f"] if mm["f"] > 0 else float("nan"),
                                             "fail": lambda mm: mm["f"]})


# ================================================================== Part C from here
NAN = float("nan")
MAIN_MODELS = ("q7", "l8")
MAIN = list(LG.MAIN)                       # de tr ru hi zh as
TEST = list(LG.TEST)                       # MAIN + fr es + ur zh-Hant
LANG_ORDER = ["en"] + TEST
POOL_ARMS = ("T1", "teacher")              # arms that also get a pooled P1+P2 cell (v4.2: P1 and P2 for final numbers)
SEED_FMTS = ("F1", "F3", "F4")
BUDGET = 150_000                           # rows kept in memory (LRU over (state, format) slices; soft: the
                                           # states pinned by the current computation are never dropped)
CLASS_NAMES = {"number": "year", "proper": "proper", "common": "common"}
PENDING = "pending Part D"
POST_HOC = "post-hoc correction"

NAME_RE = re.compile(r"^(?P<m>[a-z0-9]+)_(?P<kind>bat|full)_(?P<arm>.+?)_(?P<split>P\d)(?P<world>[AB]?)"
                     r"(?P<sfx>_x\d+)?(?P<shown>_shown)?(?:_natural_(?P<nl>.+))?$")
NATIVE_RE = re.compile(r"^(?P<m>[a-z0-9]+)_native_(?P<arm>parent|T[^_]*)(?:_(?P<split>P\d)(?P<world>[AB]))?$")
C2_RE = re.compile(r"^(?P<m>[a-z0-9]+)_c2_(?P<arm>.+)$")
M8_RE = re.compile(r"^(?P<m>[a-z0-9]+)_(?P=m)_(?P<arm>.+)_m8$")

KEEP = ("fact_id", "entity", "relation", "changed", "world", "q_lang", "template", "condition", "fmt", "correct",
        "chance_p", "side", "k")
LP_KEYS = ("gold", "same_label", "lp_gold_l", "lp_other_l", "lp_gold_en", "lp_other_en")
LP_FMTS = ("F3", "native")                 # answers, LPI and effect shares are read from F3 (and native) rows only
_FLOATS: Dict[float, float] = {}           # one object per distinct chance_p value
DEDUP = ("fmt", "fact_id", "world", "q_lang", "template", "condition", "side", "k")

try:                                       # orjson is ~4x faster; it rejects NaN literals (json.loads handles them)
    from orjson import loads as _loads
except ImportError:                        # pragma: no cover
    _loads = json.loads


def _repairs():
    import study_repairs as R              # scripts/study_repairs.py: add_contrast, case_cell, load_rows, c2_key
    return R


# ------------------------------------------------------------------ discovery and the row store
def parse_name(n: str) -> Optional[dict]:
    d = NAME_RE.match(n)
    return d.groupdict() if d else None


def kind_of(worlds: Iterable[str]) -> str:
    w = set(worlds)
    return "paired" if {"A", "B"} <= w else ("acc_A" if "A" in w else "acc_B")


def discover() -> Dict[tuple, dict]:
    """(model, arm, split) -> {files: [(name, vm)], worlds, kind, vms}; bat, full, natural and shown files of one
    state merge; arms in POOL_ARMS with P1 and P2 also get a virtual (model, arm, 'P1+P2')."""
    groups: Dict[tuple, dict] = {}
    for n, p in sorted(files().items()):
        d = parse_name(n)
        if not d:
            continue
        g = (d["m"], d["arm"] + (d["sfx"] or ""), d["split"])
        info = groups.setdefault(g, {"files": [], "worlds": set()})
        info["files"].append((n, vm_of(p)))
        info["worlds"] |= set(d["world"] or "AB")
    for g, info in groups.items():
        info["kind"] = kind_of(info["worlds"])
        info["vms"] = sorted({v for _, v in info["files"]})
        wv = defaultdict(set)
        for n, v in info["files"]:
            wv[parse_name(n)["world"] or "AB"].add(v)
        if len(info["vms"]) > 1:
            info["note"] = "rows from several folders: " + "; ".join(
                f"world {w}: {', '.join(sorted(v))}" for w, v in sorted(wv.items()))
    for (m, arm, split) in list(groups):
        if split == "P1" and arm in POOL_ARMS and (m, arm, "P2") in groups:
            a, b = groups[(m, arm, "P1")], groups[(m, arm, "P2")]
            if a["kind"] == b["kind"]:
                groups[(m, arm, "P1+P2")] = {"files": a["files"] + b["files"], "worlds": a["worlds"] | b["worlds"],
                                              "kind": a["kind"], "vms": sorted(set(a["vms"]) | set(b["vms"])),
                                              "virtual": [(m, arm, "P1"), (m, arm, "P2")]}
    return groups


def iter_slim(path: str) -> Iterator[dict]:
    """The rows of one pred file with only the fields Part C reads (strings interned; answer and LPI fields on F3 /
    native rows only; condition kept only when it is not 'closed', which metrics' join treats alike since a cell
    never mixes conditions); F9 rows also get the R1 contrastive score (correct_contrast, chance_p_contrast = 1/2)."""
    add_contrast = _repairs().add_contrast
    with gzip.open(path, "rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = _loads(line)
            except ValueError:
                r = json.loads(line)
            s = {}
            for k in KEEP:
                if k in r:
                    v = r[k]
                    s[k] = sys.intern(v) if type(v) is str else v
            if s.get("condition") == "closed":        # the default: dropped so a Core row fits a 10-key dict
                del s["condition"]
            if type(s.get("chance_p")) is float:
                s["chance_p"] = _FLOATS.setdefault(s["chance_p"], s["chance_p"])
            if s.get("fmt") in LP_FMTS:
                for k in LP_KEYS:
                    if k in r:
                        s[k] = r[k]
            if s.get("fmt") == "F9":
                c = add_contrast({"yn_gold": r.get("yn_gold"), "yn_other": r.get("yn_other")})
                s["correct_contrast"] = c["correct_contrast"]
                if "chance_p_contrast" in c:
                    s["chance_p_contrast"] = c["chance_p_contrast"]
            yield s


def read_rows(paths: Sequence[str], stats: Optional[Dict[str, dict]] = None) -> List[dict]:
    """Slim rows of several files, deduplicated on DEDUP: a key written twice (a re-run step appends, or the same item
    in two files of one state) keeps the last-written row."""
    keyed: Dict[tuple, dict] = {}
    for p in paths:
        st = Counter()
        for r in iter_slim(p):
            st["rows_read"] += 1
            k = tuple(r.get(x) for x in DEDUP)
            if k in keyed:
                st["duplicates_replaced"] += 1
            keyed[k] = r
        if stats is not None:
            stats[os.path.basename(p)[:-len(".jsonl.gz")]] = dict(st, vm=vm_of(p))
    return list(keyed.values())


class Store:
    """Rows per (state, format) slice, kept under a row budget (least recently used slices are dropped and re-read
    on demand); the per-cell folder map is kept for good."""

    def __init__(self, groups: Dict[tuple, dict], budget: int = BUDGET):
        self.groups, self.budget = groups, budget
        self.slices: "OrderedDict[tuple, Dict[str, List[dict]]]" = OrderedDict()
        self.n = 0
        self.layout: Dict[tuple, Dict[str, Dict[str, List[str]]]] = {}
        self.reads: Dict[str, dict] = {}
        self.loads: Counter = Counter()
        self.pin: set = set()

    def members(self, g: Optional[tuple]) -> List[tuple]:
        info = self.groups.get(g) if g else None
        return [] if info is None else list(info.get("virtual") or [g])

    @contextmanager
    def pinned(self, *gs: Optional[tuple]):
        """Keep these states' slices in memory while a computation alternates between them (no reload thrash)."""
        old = self.pin
        self.pin = old | {x for g in gs for x in self.members(g)}
        try:
            yield
        finally:
            self.pin = old

    def kind(self, g: tuple) -> str:
        return self.groups[g]["kind"]

    def _load(self, g: tuple) -> None:
        keyed: Dict[tuple, dict] = {}
        where = defaultdict(set)
        for name, vm in self.groups[g]["files"]:
            st = Counter()
            for r in iter_slim(files()[name]):
                st["rows_read"] += 1
                k = tuple(r.get(x) for x in DEDUP)
                if k in keyed:
                    st["duplicates_replaced"] += 1
                keyed[k] = r
                where[(r.get("fmt"), r.get("q_lang"))].add(vm)
            self.reads[name] = dict(st, vm=vm)
        by: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in keyed.values():
            by[r.get("fmt")][r.get("q_lang")].append(r)
        del keyed
        lay = {}
        for fmt, d in by.items():
            lay[fmt] = {l: sorted(where[(fmt, l)]) for l in d}
            key = (g, fmt)
            if key in self.slices:
                self.n -= sum(len(v) for v in self.slices.pop(key).values())
            self.slices[key] = dict(d)
            self.n += sum(len(v) for v in d.values())
        self.layout[g] = lay
        self.loads[g] += 1
        for key in list(self.slices):
            if self.n <= self.budget:
                break
            if key[0] != g and key[0] not in self.pin:
                self.n -= sum(len(v) for v in self.slices.pop(key).values())

    def fmt_map(self, g: tuple) -> Dict[str, Dict[str, List[str]]]:
        """format -> language -> folders the rows came from."""
        info = self.groups[g]
        if "virtual" in info:
            out: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
            for p in info["virtual"]:
                for f, d in self.fmt_map(p).items():
                    for l, v in d.items():
                        out[f][l] |= set(v)
            return {f: {l: sorted(v) for l, v in d.items()} for f, d in out.items()}
        if g not in self.layout:
            self._load(g)
        return self.layout[g]

    def rows(self, g: Optional[tuple], fmt: str, lang: str) -> List[dict]:
        if g is None or g not in self.groups:
            return []
        info = self.groups[g]
        if "virtual" in info:
            return [r for p in info["virtual"] for r in self.rows(p, fmt, lang)]
        key = (g, fmt)
        if key not in self.slices:
            if g in self.layout and fmt not in self.layout[g]:
                return []
            self._load(g)
            if key not in self.slices:
                return []
        self.slices.move_to_end(key)
        return self.slices[key].get(lang, [])

    def drop(self) -> None:
        self.slices.clear(); self.n = 0


# ------------------------------------------------------------------ bootstrap, chance, verdicts
_WCACHE: "OrderedDict[int, np.ndarray]" = OrderedDict()


def _weights(n: int) -> np.ndarray:
    """(draws, n) resampling counts of metrics.draws_idx (the draws of metrics.boot_stats)."""
    W = _WCACHE.get(n)
    if W is None:
        idx = M.draws_idx(n, M.DRAWS, M.SEED)
        W = np.zeros((M.DRAWS, n))
        np.add.at(W, (np.repeat(np.arange(M.DRAWS), n), idx.ravel()), 1.0)
        _WCACHE[n] = W
        while len(_WCACHE) > 6:
            _WCACHE.popitem(last=False)
    else:
        _WCACHE.move_to_end(n)
    return W


def _fin(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v if math.isfinite(v) else NAN


def _pct(s: np.ndarray, q: float) -> float:
    return float(np.percentile(s, q)) if len(s) else NAN


def fboot(tables: Dict[str, Dict[str, float]], stats: Dict[str, Callable], universe: str = "intersection",
          nulls: Optional[Dict[str, float]] = None, keep: bool = False) -> Dict[str, dict]:
    """metrics.boot_stats with vectorised statistics: each fn receives {table: means} as floats (estimate) and as
    (draws,) arrays (bootstrap), so it must use array arithmetic. Same entities, draws, NaN handling, percentiles and
    p-values (against nulls[stat], default 0)."""
    names = list(tables)
    sets = [set(t) for t in tables.values()]
    if not sets:
        ents = []
    else:
        ents = sorted(set.intersection(*sets) if universe == "intersection" else set().union(*sets))
    n = len(ents)
    if n == 0:
        return {k: {"est": NAN, "lo": NAN, "hi": NAN, "n_entities": 0, "p_greater": NAN, "p_less": NAN,
                    "p_two": NAN} for k in stats}
    pos = {e: j for j, e in enumerate(ents)}
    V = np.zeros((len(names), n)); Mk = np.zeros((len(names), n))
    for i, t in enumerate(names):
        for e, v in tables[t].items():
            j = pos.get(e)
            if j is not None and v is not None and math.isfinite(v):
                V[i, j] = v; Mk[i, j] = 1.0
    W = _weights(n)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        bs = (W @ V.T) / (W @ Mk.T)
        full = V.sum(1) / Mk.sum(1)
    out = {}
    for sname, fn in stats.items():
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            try:
                est = _fin(fn({t: full[i] for i, t in enumerate(names)}))
            except (ZeroDivisionError, KeyError):
                est = NAN
            s = np.array(np.broadcast_to(np.asarray(fn({t: bs[:, i] for i, t in enumerate(names)}), dtype=float),
                                         (M.DRAWS,)))
        s[~np.isfinite(s)] = np.nan
        fin = s[np.isfinite(s)]
        r = {"est": est, "lo": _pct(fin, 2.5), "hi": _pct(fin, 97.5), "n_entities": n, "n_finite_draws": int(len(fin))}
        r.update(M._pvals(s, (nulls or {}).get(sname, 0.0)))
        if keep:
            r["samples"] = s
        out[sname] = r
    return out


_CHANCE: Dict[tuple, Tuple[float, float]] = {}


def chance2(rows: List[dict], key: str = "correct", kind: str = "paired") -> Tuple[float, float]:
    """(simulated, exact) chance of metrics.chance (10,000 simulations), cached on the exact unit list (same units in
    the same order with the same probabilities give the same simulation); all-zero probabilities give 0 exactly."""
    pk = M._p_key(key)
    if kind == "any":
        units = tuple((r["fact_id"], r.get("entity"), r.get("template"), r.get("q_lang"), r.get(pk), 0)
                      for r in rows if r.get("changed") and r.get(key) is not None)
    else:
        units = tuple((a["fact_id"], a.get("entity"), a.get("template"), a.get("q_lang"), a.get(pk), b.get(pk))
                      for a, b in M.pair_rows(rows, True) if a.get(key) is not None and b.get(key) is not None)
    if not units:
        return NAN, NAN
    ck = (kind, pk, len(units), hash(units))
    if ck not in _CHANCE:
        if not any(u[4] for u in units):
            _CHANCE[ck] = (0.0, 0.0)
        else:
            _CHANCE[ck] = tuple(float(x) for x in M.chance(rows, key, True, kind, return_exact=True))
    return _CHANCE[ck]


def exact_chance2(rows: List[dict], key: str = "correct", kind: str = "paired") -> float:
    """The exact expectation of metrics.chance (same units and weights), without the simulation."""
    pk = M._p_key(key)
    per, ent = defaultdict(list), {}
    if kind == "any":
        for r in rows:
            if r.get("changed") and r.get(key) is not None:
                per[r["fact_id"]].append(float(r.get(pk) or 0.0)); ent[r["fact_id"]] = r.get("entity") or r["fact_id"]
    else:
        for a, b in M.pair_rows(rows, True):
            if a.get(key) is not None and b.get(key) is not None:
                per[a["fact_id"]].append(float(a.get(pk) or 0.0) * float(b.get(pk) or 0.0))
                ent[a["fact_id"]] = a.get("entity") or a["fact_id"]
    em = M.entity_means({f: (ent[f], float(np.mean(v))) for f, v in per.items()})
    return float(np.mean(list(em.values()))) if em else NAN


def _cc(a, ch):
    return (a - ch) / (1.0 - ch)


def view(rows: List[dict], kind: str) -> Tuple[List[dict], str]:
    """(rows, metrics kind): a world-only state is scored on each of its world's rows on its own (kind any)."""
    if kind in ("acc_A", "acc_B"):
        w = kind[-1]
        return [r for r in rows if r.get("world") == w], "any"
    return rows, kind


def cell_kind(rows: List[dict], kind: str) -> str:
    """A paired state whose cell has rows of one world only (e.g. a Part D state run on fewer languages) is scored
    on that world."""
    if kind != "paired":
        return kind
    w = {r.get("world") for r in rows}
    return "paired" if {"A", "B"} <= w else ("acc_A" if "A" in w else ("acc_B" if "B" in w else "paired"))


def brief(r: Optional[dict], p: Optional[str] = None, digits: int = 6) -> Optional[dict]:
    if not r:
        return None
    out = {"est": r.get("est"), "lo": r.get("lo"), "hi": r.get("hi")}
    if r.get("n_entities") is not None:
        out["n_entities"] = r["n_entities"]
    if p:
        out["p"] = r.get(p)
    return out


def verdict_ci(lo, hi, direction: str, null: float = 0.0) -> str:
    """v4.2 §9: supported = the stated direction holds with the 95% CI excluding the null; refuted = the CI excludes
    an effect in the stated direction; unclear otherwise ('nonzero' has no refuted case without an equivalence band;
    'within' is the equivalence rule: supported = the CI inside ±null, refuted = the CI wholly outside it)."""
    lo, hi = _fin(lo), _fin(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "unclear"
    if direction == "above":
        return "supported" if lo > null else ("refuted" if hi <= null else "unclear")
    if direction == "below":
        return "supported" if hi < null else ("refuted" if lo >= null else "unclear")
    if direction == "nonzero":
        return "supported" if (lo > null or hi < null) else "unclear"
    if direction == "within":                  # equivalence (H11): the CI inside ±null; refuted: the CI outside it
        return "supported" if (lo >= -null and hi <= null) else ("refuted" if (lo > null or hi < -null) else "unclear")
    raise ValueError(direction)


def final_verdict(v_ci: str, reject: Optional[bool]) -> str:
    """Supported needs the CI rule and a Holm rejection; refuted is the CI rule alone; anything else is unclear."""
    if v_ci == "supported":
        return "supported" if reject else "unclear"
    return v_ci if v_ci in ("refuted", "unclear") else v_ci


# ------------------------------------------------------------------ cells
TABLES: Dict[tuple, Dict[str, float]] = {}       # (group, fmt, lang, kind, key) -> entity table (kept for re-use)


def cell_stats(rows: List[dict], kind: str, key: str = "correct", teacher: Optional[Tuple[List[dict], str]] = None,
               simulate: bool = True, breakdown: bool = True) -> Tuple[Optional[dict], Optional[dict]]:
    """One cell: accuracy with its entity-clustered CI, chance, cc and (teacher rows of the same language and format)
    tn = cc / cc(teacher) on the same draws; per relation and per answer class with the exact chance."""
    rr, kk = view(rows, kind)
    try:
        tab = M.table(rr, key, True, kk)
    except ValueError as e:
        return {"status": f"not computable: {e}"}, None
    if not tab:
        return None, None
    try:
        ch, chx = chance2(rr, key, kk) if simulate else (NAN, exact_chance2(rr, key, kk))
    except ValueError as e:
        return {"status": f"not computable: {e}"}, None
    chu = ch if simulate else chx
    b = fboot({"m": tab}, {"acc": lambda d: d["m"], "cc": lambda d: _cc(d["m"], chu)})
    out = {"acc": b["acc"]["est"], "lo": b["acc"]["lo"], "hi": b["acc"]["hi"], "n_entities": b["acc"]["n_entities"]}
    if simulate:
        out["chance"] = ch
    out.update(chance_exact=chx, cc=b["cc"]["est"], cc_lo=b["cc"]["lo"], cc_hi=b["cc"]["hi"])
    if teacher is not None:
        tr, tk = view(*teacher)
        try:
            tt = M.table(tr, key, True, tk)
            tch = chance2(tr, key, tk)[0] if simulate else exact_chance2(tr, key, tk)
        except ValueError as e:
            tt, out["tn_status"] = None, f"not computable: teacher rows: {e}"
        if tt:
            bt = fboot({"m": tab, "t": tt}, {"tn": lambda d: _cc(d["m"], chu) / _cc(d["t"], tch)})["tn"]
            out.update(tn=bt["est"], tn_lo=bt["lo"], tn_hi=bt["hi"], teacher_acc=float(np.mean(list(tt.values()))),
                       teacher_chance=tch)
        elif "tn_status" not in out:
            out["tn_status"] = "not computable: no teacher rows for this cell"
    if breakdown:
        for name, fn in (("by_relation", lambda r: r.get("relation")),
                         ("by_class", lambda r: CLASS_NAMES.get(M.answer_class(r), "other"))):
            grp, tgrp = defaultdict(list), defaultdict(list)
            for r in rows:
                grp[fn(r)].append(r)
            if teacher is not None:
                for r in teacher[0]:
                    tgrp[fn(r)].append(r)
            sub = {}
            for k in sorted(grp, key=str):
                c, _ = cell_stats(grp[k], kind, key, (tgrp[k], teacher[1]) if teacher is not None else None,
                                  simulate=False, breakdown=False)
                if c:
                    sub[str(k)] = c
            out[name] = sub
    return out, tab


def teacher_of(S: Store, g: tuple) -> Optional[tuple]:
    t = (g[0], "teacher", g[2])
    return t if g[1] != "teacher" and t in S.groups else None


def group_order(S: Store, m: str) -> List[tuple]:
    gs = [g for g in S.groups if g[0] == m]
    rank = {"teacher": 0, "T1": 1, "parent": 2}
    return sorted(gs, key=lambda g: ({"P1": 0, "P2": 1}.get(g[2], 2), rank.get(g[1], 3), g[1], g[2]))


def lang_sorted(langs: Iterable[str]) -> List[str]:
    return sorted(langs, key=lambda l: (LANG_ORDER.index(l) if l in LANG_ORDER else len(LANG_ORDER), str(l)))


def run_cells(S: Store, m: str, log: Callable[[str], None]) -> Dict:
    out = {}
    for g in group_order(S, m):
        info = S.groups[g]
        tg = teacher_of(S, g)
        tmap = S.fmt_map(tg) if tg else {}
        block = {"kind": info["kind"], "files": [{"name": n, "vm": v} for n, v in info["files"]],
                 "teacher": "/".join(tg) if tg else None, "formats": {}}
        if info.get("note"):
            block["note"] = info["note"]
        if "virtual" in info:
            block["note"] = "P1 and P2 pooled (v4.2: P1 and P2 for final numbers)"
        with S.pinned(g, tg):
            _cells_of(S, g, tg, tmap, info, block)
        out.setdefault(g[1], {})[g[2]] = block
        log(f"  cells {'/'.join(g)}: {sum(len(v) for v in block['formats'].values())} cells "
            f"(rows in memory {S.n:,})")
    return out


def _cells_of(S: Store, g: tuple, tg: Optional[tuple], tmap: dict, info: dict, block: dict) -> None:
    fm = S.fmt_map(g)
    for fmt in sorted(fm, key=str):
        fb = {}
        for lang in lang_sorted(fm[fmt]):
            rows = S.rows(g, fmt, lang)
            ck = cell_kind(rows, info["kind"])
            trows = S.rows(tg, fmt, lang) if tg and fmt in tmap else []
            teacher = (trows, ck) if trows else None
            c, tab = cell_stats(rows, ck, "correct", teacher)
            if c is None:
                continue
            c["source"] = fm[fmt][lang]
            if ck != info["kind"]:
                c["kind"] = ck
                c["note"] = f"only world {ck[-1]} rows in this cell: scored on that world"
            if teacher is None and g[1] != "teacher":
                c["tn_status"] = f"not computable: no teacher rows for {fmt} {lang}" + (
                    " (R2: the teacher was not run on the shown formats)" if fmt in ("F5", "F6", "F7", "F8i",
                                                                                     "F8ii", "F9") else "")
            if tab is not None:
                TABLES[(g, fmt, lang, ck, "correct")] = tab
            if fmt == "F9":
                cc_, tab2 = cell_stats(rows, ck, "correct_contrast", teacher)
                if cc_ is not None:
                    cc_["status"] = (f"{POST_HOC}: R1 contrastive yes/no (right if the yes-minus-no margin is "
                                     "larger for this world's answer; chance 1/2 per row). F9 is unreliable "
                                     "(R1 not accepted) and not used in any hypothesis")
                    c["post_hoc_contrastive"] = cc_
            if fmt in SEED_FMTS and ck == "paired" and g[2] == "P1":
                rA, _ = view(rows, "acc_A")
                try:
                    TABLES[(g, fmt, lang, "acc_A", "correct")] = M.table(rA, "correct", True, "any")
                except ValueError:
                    pass
            fb[lang] = c
        if fb:
            block["formats"][fmt] = fb


# ------------------------------------------------------------------ seed-to-seed vs method differences
def _mean_of(keys: Sequence[str]) -> Callable:
    def f(d):
        return sum(d[k] for k in keys) / len(keys)
    return f


def seed_vs_method(S: Store, m: str) -> Optional[Dict]:
    """Per format (F1 F3 F4) and language (and the main languages pooled): each P1 arm minus T1 on the same entity
    draws, paired (arms with both worlds) and world A only (every arm); next to the seed-to-seed differences
    (T1-seed2 - T1, paired; T7-seed2 - T7, world A: the seed-1 T7 has world A only). A method difference is
    'beyond seed noise' if its CI excludes 0 and |diff| exceeds the largest |seed difference| of that cell."""
    base = (m, "T1", "P1")
    if base not in S.groups:
        return None
    arms = sorted(a for (mm, a, sp) in S.groups if mm == m and sp == "P1" and a not in ("teacher", "parent", "T1"))
    seeds = {"paired": [("T1-seed2", "T1")], "acc_A": [("T1-seed2", "T1"), ("T7-seed2", "T7")]}
    out = {"definition": "arm - T1 (P1) per format and language on the same entity draws; 'paired' = both "
                         "worlds, 'acc_A' = world-A rows only (every arm); 'seed' = T1-seed2 - T1 and T7-seed2 - T7 "
                         "(world A: the seed-1 T7 has world A only); beyond_seed_noise = CI excludes 0 and |diff| > "
                         "the largest |seed difference| of the cell; 'main' = mean over the main languages",
           "arms": arms, "formats": {}}
    for fmt in SEED_FMTS:
        fo = {}
        for lang in ["en"] + TEST + ["main"]:
            ls = MAIN if lang == "main" else [lang]
            lo = {}
            for vk in ("paired", "acc_A"):
                T = {}
                for a in ["T1"] + arms:
                    for l in ls:
                        tab = TABLES.get(((m, a, "P1"), fmt, l, vk, "correct"))
                        if tab:
                            T[f"{a}|{l}"] = tab
                have = {a for a in ["T1"] + arms if all(f"{a}|{l}" in T for l in ls)}
                if "T1" not in have:
                    continue
                stats = {}
                pairs = [(a, "T1") for a in sorted(have - {"T1"})]
                pairs += [s for s in seeds[vk] if s[0] in have and s[1] in have and s not in pairs]
                for a, ref in pairs:
                    ka, kr = [f"{a}|{l}" for l in ls], [f"{ref}|{l}" for l in ls]
                    stats[f"{a} - {ref}"] = (lambda d, ka=ka, kr=kr: _mean_of(ka)(d) - _mean_of(kr)(d))
                if not stats:
                    continue
                res = fboot({k: v for k, v in T.items() if k.split("|")[0] in have}, stats,
                            universe="union" if lang == "main" else "intersection")
                seed_keys = [f"{a} - {r}" for a, r in seeds[vk] if f"{a} - {r}" in res]
                noise = max((abs(res[k]["est"]) for k in seed_keys if math.isfinite(res[k]["est"])), default=None)
                blk = {"seed": {k: brief(res[k], "p_two") for k in seed_keys}, "methods": {}, "seed_noise": noise}
                for k, r in res.items():
                    if k in seed_keys:
                        continue
                    e = brief(r, "p_two")
                    excl = math.isfinite(r["lo"]) and (r["lo"] > 0 or r["hi"] < 0)
                    e["ci_excludes_0"] = bool(excl)
                    e["beyond_seed_noise"] = (bool(excl and abs(r["est"]) > noise) if noise is not None else None)
                    blk["methods"][k] = e
                lo[vk] = blk
            if lo:
                fo[lang] = lo
        out["formats"][fmt] = fo
    return out


# ------------------------------------------------------------------ hypothesis tables (per model)
def t1_group(S: Store, m: str, pooled: bool = True) -> Optional[tuple]:
    for g in ([(m, "T1", "P1+P2")] if pooled else []) + [(m, "T1", "P1")]:
        if g in S.groups:
            return g
    return None


def _tab(S: Store, g: Optional[tuple], fmt: str, lang: str, key: str = "correct",
         filt: Optional[Callable[[dict], bool]] = None, teacher: bool = False) -> Tuple[Optional[dict], float]:
    """(entity table, simulated chance) of a state's cell, optionally filtered; (None, nan) if absent."""
    if g is None or g not in S.groups:
        return None, NAN
    rows = S.rows(g, fmt, lang)
    if filt:
        rows = [r for r in rows if filt(r)]
    if not rows:
        return None, NAN
    rr, kk = view(rows, cell_kind(rows, S.kind(g)))
    try:
        return M.table(rr, key, True, kk) or None, chance2(rr, key, kk)[0]
    except ValueError:
        return None, NAN


def native_rows(m: str, arm: str) -> List[dict]:
    """Native (mLAMA-style) rows of a state; a T1 state's P1B rows are relabelled world B and the parent's are
    duplicated as worlds A and B, so ΔLPI joins each trained state to the parent (both T1 states, one item set)."""
    out = []
    for n, p in sorted(files().items()):
        d = NATIVE_RE.match(n)
        if not d or d["m"] != m or d["arm"] != arm:
            continue
        rows = read_rows([p])
        if arm == "parent":
            out += [dict(r, world=w) for r in rows for w in "AB"]
        else:
            out += [dict(r, world=d["world"] or r.get("world")) for r in rows]
    return out


def _h20_tables(S: Store, g1: tuple, tpool: Optional[tuple], h20: dict) -> None:
    for l in ["en"] + MAIN:
        for cls in ("year", "word"):
            isyear = cls == "year"
            filt = (lambda r, y=isyear: (M.answer_class(r) == "number") == y)
            for who, g in (("m", g1), ("t", tpool)):
                tab, ch = _tab(S, g, "F3", l, filt=filt)
                if tab:
                    h20["tables"][f"{who}|{l}|{cls}"] = tab; h20["chance"][f"{who}|{l}|{cls}"] = ch
            sub = [r for r in S.rows(g1, "F3", l) if filt(r) and r.get("condition", "closed") == "closed"]
            try:
                h20["es"][f"{l}|{cls}"] = M.entity_means(M.delta_values(sub, "l"))
            except ValueError:
                pass


def model_tables(S: Store, m: str, anchors: Optional[dict], log: Callable[[str], None]) -> Dict:
    """Everything the pooled hypotheses need from one model's rows: entity tables and chances (small), so the rows
    can be dropped before the next model."""
    T: Dict[str, object] = {}
    g1, g1p = t1_group(S, m), t1_group(S, m, pooled=False)
    tpool = (m, "teacher", g1[2]) if g1 else None
    # H1 behavioural (DX5): unsaid share among F3 failures, T1, main languages; P1+P2 primary, P1 as DX5
    perA: Dict[str, dict] = {}
    for tag, g in (("h1", g1), ("h1_p1", g1p)):
        if g is None:
            continue
        per = {}
        for l in MAIN:
            with S.pinned(g):
                rows = S.rows(g, "F3", l) + S.rows(g, "F4", l)
            if not rows:
                continue
            k = cell_kind(rows, S.kind(g))
            per[l] = _uf_tables(unsaid_tables(rows, "paired" if k == "paired" else "A"))
            if tag == "h1":                    # H11's taught side: single-world (world A) labels, as ECLeKTic's
                perA[l] = _uf_tables(unsaid_tables(rows, "A"))
        T[tag] = per
    T["h1_A"] = perA
    # H2: ΔLPI taught (T1 P1, F3, main languages; entity) vs native (item), joined to the parent
    gp = (m, "parent", "P1")
    if g1p and gp in S.groups:
        with S.pinned(g1p, gp):
            taught = {l: S.rows(g1p, "F3", l) for l in MAIN}
            parent = {l: S.rows(gp, "F3", l) for l in MAIN}
        nt, npar = native_rows(m, "T1"), native_rows(m, "parent")
        h2 = {"taught": M.delta_lpi_table([r for l in MAIN for r in taught[l]], [r for l in MAIN for r in parent[l]],
                                          True, "entity"),
              "native": M.delta_lpi_table(nt, npar, True, "fact_id") if nt and npar else {},
              "taught_by_lang": {l: M.delta_lpi_table(taught[l], parent[l], True, "entity") for l in MAIN},
              "native_by_lang": {}, "native_langs": sorted({r["q_lang"] for r in nt})}
        for l in h2["native_langs"]:
            h2["native_by_lang"][l] = M.delta_lpi_table([r for r in nt if r["q_lang"] == l],
                                                        [r for r in npar if r["q_lang"] == l], True, "fact_id")
        mref = M.matched_native_reference([r for l in MAIN for r in taught[l]], nt) if nt else None
        if mref is not None and not mref.get("n_values"):
            mref = {"status": "not computable: no answer value in common (native rows keep Wikidata ids as gold, "
                              "e.g. 'Q7737'; taught rows keep English labels)", **mref}
        h2["matched_native_reference"] = mref
        h2["n_native_rows"] = len(nt)
        T["h2"] = h2
        del taught, parent, nt, npar
    # H5 (Part D: T3), H6 (T5 ur / hi), T4 (zh-Hant / zh): teacher-normalised pieces, F3, P1
    gt = (m, "teacher", "P1")
    for tag, arm, langs in (("h5_t3", "T3", ("en", "ru")), ("h5_t1", "T1", ("en", "ru", "zh", "hi")),
                            ("h5_t4", "T4", ("en", "zh")), ("h5_t5", "T5", ("en", "hi")),
                            ("h6", "T5", ("ur", "hi")), ("h6_t4", "T4", ("zh-Hant", "zh"))):
        ga = (m, arm, "P1")
        if ga not in S.groups:
            continue
        piece = {}
        for l in langs:
            with S.pinned(ga, gt):
                a, ca = _tab(S, ga, "F3", l)
                rows, trows = S.rows(ga, "F3", l), S.rows(gt, "F3", l)
            tkind = cell_kind(rows, S.kind(ga)) if rows else "paired"
            tr, tk = view(trows, tkind)
            try:
                t, ct = (M.table(tr, "correct", True, tk) or None, chance2(tr, "correct", tk)[0]) if tr else (None, NAN)
            except ValueError:
                t, ct = None, NAN
            piece[l] = {"a": a, "ca": ca, "t": t, "ct": ct}
        T[tag] = piece
    # H19: T12a (A-ML) and T12b (A-EN), F3 paired, main languages, anchored vs unanchored entities
    if anchors:
        anc = set(anchors.get("anchored", [])); una = set(anchors.get("unanchored", []))
        h19 = {}
        for arm in ("T12a", "T12b"):
            g = (m, arm, "P1")
            if g not in S.groups:
                continue
            for l in MAIN:
                tab, _ = _tab(S, g, "F3", l)
                if tab:
                    h19[f"{arm}|{l}|anc"] = {e: v for e, v in tab.items() if e in anc}
                    h19[f"{arm}|{l}|una"] = {e: v for e, v in tab.items() if e in una}
        T["h19"] = h19
    # H20: two barriers, T1 (P1+P2) with the teacher; accuracy (tn) and effect-share versions
    if g1:
        h20 = {"tables": {}, "chance": {}, "es": {}}
        with S.pinned(g1, tpool):
            _h20_tables(S, g1, tpool, h20)
        T["h20"] = h20
    # H21: recognition minus recall, T1 P1 (F7 from the Full battery, F1 from the Core battery)
    if g1p:
        h21 = {"tables": {}, "chance": {}}
        for l in ["en"] + MAIN:
            for fmt in ("F7", "F1"):
                tab, ch = _tab(S, g1p, fmt, l)
                if tab:
                    h21["tables"][f"{fmt}|{l}"] = tab; h21["chance"][f"{fmt}|{l}"] = ch
        T["h21"] = h21
    # why-chain link 3: T1 F2 / F3 / F4 (P1, the Full battery has F2), main languages
    if g1p:
        T["link3"] = {f"{fmt}|{l}": TABLES.get((g1p, fmt, l, "paired", "correct")) or _tab(S, g1p, fmt, l)[0]
                      for fmt in ("F2", "F3", "F4") for l in MAIN}
    log(f"  hypothesis tables {m} (rows in memory {S.n:,})")
    return T


# ------------------------------------------------------------------ pooled hypotheses from the tables
def _entry(claim: str, statistic: str, r: Optional[dict], p_key: Optional[str], direction: str, null: float = 0.0,
           status: str = "computed", **extra) -> Dict:
    e = {"claim": claim, "statistic": statistic, "status": status}
    if r is None:
        e.update(est=None, lo=None, hi=None, p=None, verdict_ci="unclear")
    else:
        e.update(est=r.get("est"), lo=r.get("lo"), hi=r.get("hi"), p=r.get(p_key) if p_key else r.get("p"),
                 n_entities=r.get("n_entities"), verdict_ci=verdict_ci(r.get("lo"), r.get("hi"), direction, null))
    e["direction"] = f"{direction} {null:g}"
    e.update(extra)
    return e


def pending(claim: str, statistic: str, needs: str) -> Dict:
    return {"claim": claim, "statistic": statistic, "status": PENDING, "needs": needs, "est": None, "lo": None,
            "hi": None, "p": None, "verdict_ci": "pending", "verdict": "pending"}


def h1_pooled(MT: Dict[str, Dict], tag: str = "h1") -> Optional[Dict]:
    tabs, keys = {}, []
    for m, T in MT.items():
        for l, d in (T.get(tag) or {}).items():
            if d["f"]:
                tabs[f"{m}|{l}|u"] = d["u"]; tabs[f"{m}|{l}|f"] = d["f"]; keys.append(f"{m}|{l}")
    if not keys:
        return None
    share = (lambda d: sum(d[k + "|u"] for k in keys) / sum(d[k + "|f"] for k in keys))
    res = fboot(tabs, {"share": share, "fail": lambda d: sum(d[k + "|f"] for k in keys) / len(keys)}, "union",
                {"share": 0.5})
    per = {}
    for k in keys:
        r = fboot({"u": tabs[k + "|u"], "f": tabs[k + "|f"]}, {"share": lambda d: d["u"] / d["f"]}, "union",
                  {"share": 0.5})["share"]
        per[k] = brief(r)
    return {"pooled": res, "per_model_lang": per, "cells": keys}


def h2_pooled(MT: Dict[str, Dict]) -> Optional[Dict]:
    tt, tn_ = defaultdict(list), defaultdict(list)
    per_model = {}
    for m, T in MT.items():
        h = T.get("h2")
        if not h or not h["taught"]:
            continue
        for e, v in h["taught"].items():
            tt[e].append(v)
        for i, v in h["native"].items():
            tn_[i].append(v)
        pm = {"dlpi_taught": brief(M.boot_mean(h["taught"])),
              "dlpi_native": brief(M.boot_mean(h["native"])) if h["native"] else None,
              "pull": brief(M.boot_two_sample(h["taught"], h["native"]), "p_less") if h["native"] else None,
              "matched_native_reference": h.get("matched_native_reference"),
              "native_rows": h.get("n_native_rows"), "by_lang": {}}
        for l, t in h["taught_by_lang"].items():
            nl = h["native_by_lang"].get(l)
            pm["by_lang"][l] = {"dlpi_taught": brief(M.boot_mean(t)) if t else None,
                                "dlpi_native": brief(M.boot_mean(nl)) if nl else None,
                                "pull": brief(M.boot_two_sample(t, nl), "p_less") if t and nl else None}
        per_model[m] = pm
    if not tt:
        return None
    tx = {e: float(np.mean(v)) for e, v in tt.items()}
    ty = {i: float(np.mean(v)) for i, v in tn_.items()}
    if not ty:
        return {"pull": None, "per_model": per_model, "status": "not computable: no native rows"}
    return {"pull": M.boot_two_sample(tx, ty), "dlpi_taught": M.boot_mean(tx), "dlpi_native": M.boot_mean(ty),
            "per_model": per_model, "n_models": len(per_model)}


def ratio_pooled(MT: Dict[str, Dict], tag: str, num: str, den: str, null: float) -> Optional[Dict]:
    """(mean over models of tn(num)) / (mean over models of tn(den)); tn = cc(arm) / cc(teacher), F3, P1."""
    tabs, ch, ms = {}, {}, []
    for m, T in MT.items():
        p = T.get(tag)
        if not p or any(p.get(l) is None or not p[l]["a"] or not p[l]["t"] for l in (num, den)):
            continue
        ms.append(m)
        for l in (num, den):
            tabs[f"{m}|a|{l}"] = p[l]["a"]; tabs[f"{m}|t|{l}"] = p[l]["t"]
            ch[f"{m}|a|{l}"] = p[l]["ca"]; ch[f"{m}|t|{l}"] = p[l]["ct"]
    if not ms:
        return None

    def tnf(d, m, l):
        return _cc(d[f"{m}|a|{l}"], ch[f"{m}|a|{l}"]) / _cc(d[f"{m}|t|{l}"], ch[f"{m}|t|{l}"])
    stats = {"share": lambda d: sum(tnf(d, m, num) for m in ms) / sum(tnf(d, m, den) for m in ms)}
    for m in ms:
        stats[f"share:{m}"] = (lambda d, m=m: tnf(d, m, num) / tnf(d, m, den))
        stats[f"tn_{num}:{m}"] = (lambda d, m=m: tnf(d, m, num))
        stats[f"tn_{den}:{m}"] = (lambda d, m=m: tnf(d, m, den))
    return {"res": fboot(tabs, stats, "union", {"share": null}), "models": ms}


def h5_pooled(MT: Dict[str, Dict], arm_tag: str = "h5_t3", lang: str = "ru") -> Optional[Dict]:
    """Teacher-normalised (T3: EN ÷ RU) − (T1: RU ÷ EN), F3, P1. v4.2's secondary ZH and HI: the same with the FT-ZH
    (T4, h5_t4) and FT-HI (T5, h5_t5) states in place of FT-RU (T3)."""
    tabs, ch, ms = {}, {}, []
    for m, T in MT.items():
        a, b = T.get(arm_tag), T.get("h5_t1")
        if not a or not b or any(not x.get(l) or not x[l]["a"] or not x[l]["t"] for x in (a, b) for l in ("en", lang)):
            continue
        ms.append(m)
        for arm, x in (("T3", a), ("T1", b)):
            for l in ("en", lang):
                tabs[f"{m}|{arm}|{l}"] = x[l]["a"]; ch[f"{m}|{arm}|{l}"] = x[l]["ca"]
                tabs[f"{m}|t|{l}"] = x[l]["t"]; ch[f"{m}|t|{l}"] = x[l]["ct"]
    if not ms:
        return None

    def tnf(d, m, arm, l):
        return _cc(d[f"{m}|{arm}|{l}"], ch[f"{m}|{arm}|{l}"]) / _cc(d[f"{m}|t|{l}"], ch[f"{m}|t|{l}"])

    def stat(d, mm):
        return sum(tnf(d, m, "T3", "en") / tnf(d, m, "T3", lang) - tnf(d, m, "T1", lang) / tnf(d, m, "T1", "en")
                   for m in mm) / len(mm)
    stats = {"asym": lambda d: stat(d, ms)}
    stats.update({f"asym:{m}": (lambda d, m=m: stat(d, [m])) for m in ms})
    return {"res": fboot(tabs, stats, "union"), "models": ms}


def h19_pooled(MT: Dict[str, Dict]) -> Optional[Dict]:
    tabs, keys = {}, []
    for m, T in MT.items():
        h = T.get("h19") or {}
        for l in MAIN:
            ks = [f"{arm}|{l}|{g}" for arm in ("T12a", "T12b") for g in ("anc", "una")]
            if all(h.get(k) for k in ks):
                for k in ks:
                    tabs[f"{m}|{k}"] = h[k]
                keys.append(f"{m}|{l}")
    if not keys:
        return None

    def did(d, ks):
        return sum((d[f"{k.split('|')[0]}|T12a|{k.split('|')[1]}|anc"] - d[f"{k.split('|')[0]}|T12a|{k.split('|')[1]}|una"])
                   - (d[f"{k.split('|')[0]}|T12b|{k.split('|')[1]}|anc"] - d[f"{k.split('|')[0]}|T12b|{k.split('|')[1]}|una"])
                   for k in ks) / len(ks)
    stats = {"did": lambda d: did(d, keys)}
    for m in sorted({k.split("|")[0] for k in keys}):
        km = [k for k in keys if k.startswith(m + "|")]
        stats[f"did:{m}"] = (lambda d, km=km: did(d, km))
        for arm in ("T12a", "T12b"):
            stats[f"anchored_minus_unanchored:{m}:{arm}"] = (
                lambda d, km=km, arm=arm: sum(d[f"{k.split('|')[0]}|{arm}|{k.split('|')[1]}|anc"]
                                              - d[f"{k.split('|')[0]}|{arm}|{k.split('|')[1]}|una"] for k in km) / len(km))
    return {"res": fboot(tabs, stats, "union"), "cells": keys}


def h20_pooled(MT: Dict[str, Dict]) -> Optional[Dict]:
    tabs, ch, keys = {}, {}, []
    for m, T in MT.items():
        h = T.get("h20")
        if not h:
            continue
        need = lambda l: [f"{w}|{l}|{c}" for w in ("m", "t") for c in ("year", "word")]  # noqa: E731
        if not all(k in h["tables"] for k in need("en")):
            continue
        for l in MAIN:
            if all(k in h["tables"] for k in need(l)):
                keys.append(f"{m}|{l}")
        for k, v in h["tables"].items():
            tabs[f"{m}|{k}"] = v; ch[f"{m}|{k}"] = h["chance"][k]
    if not keys:
        return None

    def tnf(d, m, l, c):
        return _cc(d[f"{m}|m|{l}|{c}"], ch[f"{m}|m|{l}|{c}"]) / _cc(d[f"{m}|t|{l}|{c}"], ch[f"{m}|t|{l}|{c}"])

    def reading(d, ks):
        return sum(tnf(d, k.split("|")[0], "en", "year") - tnf(d, k.split("|")[0], k.split("|")[1], "year")
                   for k in ks) / len(ks)

    def word_gap(d, ks):
        return sum(tnf(d, k.split("|")[0], "en", "word") - tnf(d, k.split("|")[0], k.split("|")[1], "word")
                   for k in ks) / len(ks)
    stats = {"reading_gap": lambda d: reading(d, keys), "saying_gap": lambda d: word_gap(d, keys) - reading(d, keys),
             "word_gap": lambda d: word_gap(d, keys)}
    per = {}
    for k in keys:
        per[k] = fboot({kk: v for kk, v in tabs.items() if kk.startswith(k.split("|")[0] + "|")},
                       {"reading_gap": lambda d, k=k: reading(d, [k]),
                        "saying_gap": lambda d, k=k: word_gap(d, [k]) - reading(d, [k])}, "union")
    # effect-share version: reading gap = 1 - ES_year(l) / ES_year(en); saying gap = ES_year ratio - ES_word ratio
    es, ekeys = {}, []
    for m, T in MT.items():
        e = (T.get("h20") or {}).get("es", {})
        for l in MAIN:
            if all(e.get(f"{x}|{c}") for x in (l, "en") for c in ("year", "word")):
                ekeys.append(f"{m}|{l}")
        for k, v in e.items():
            es[f"{m}|{k}"] = v

    def esr(d, k, c):
        m, l = k.split("|")
        return d[f"{m}|{l}|{c}"] / d[f"{m}|en|{c}"]
    es_res = fboot(es, {"reading_gap": lambda d: sum(1 - esr(d, k, "year") for k in ekeys) / len(ekeys),
                        "saying_gap": lambda d: sum(esr(d, k, "year") - esr(d, k, "word") for k in ekeys) / len(ekeys)},
                   "union") if ekeys else None
    return {"res": fboot(tabs, stats, "union"), "cells": keys, "per_model_lang": per, "effect_share": es_res}


def h21_pooled(MT: Dict[str, Dict]) -> Optional[Dict]:
    tabs, ch, keys = {}, {}, []
    for m, T in MT.items():
        h = T.get("h21")
        if not h or not all(k in h["tables"] for k in ("F7|en", "F1|en")):
            continue
        for l in MAIN:
            if f"F7|{l}" in h["tables"] and f"F1|{l}" in h["tables"]:
                keys.append(f"{m}|{l}")
        for k, v in h["tables"].items():
            tabs[f"{m}|{k}"] = v; ch[f"{m}|{k}"] = h["chance"][k]
    if not keys:
        return None

    def share(d, m, fmt, l):
        return _cc(d[f"{m}|{fmt}|{l}"], ch[f"{m}|{fmt}|{l}"]) / _cc(d[f"{m}|{fmt}|en"], ch[f"{m}|{fmt}|en"])

    def rmr(d, ks):
        return sum(share(d, k.split("|")[0], "F7", k.split("|")[1]) - share(d, k.split("|")[0], "F1", k.split("|")[1])
                   for k in ks) / len(ks)
    stats = {"rmr": lambda d: rmr(d, keys),
             "recognition_share": lambda d: sum(share(d, k.split("|")[0], "F7", k.split("|")[1]) for k in keys) / len(keys),
             "recall_share": lambda d: sum(share(d, k.split("|")[0], "F1", k.split("|")[1]) for k in keys) / len(keys)}
    per = {k: brief(fboot({kk: v for kk, v in tabs.items() if kk.startswith(k.split("|")[0] + "|")},
                          {"rmr": lambda d, k=k: rmr(d, [k])}, "union")["rmr"]) for k in keys}
    return {"res": fboot(tabs, stats, "union"), "cells": keys, "per_model_lang": per}


def diff_tables(pairs: Dict[str, Tuple[Optional[dict], Optional[dict]]], two_sided: bool = True) -> Dict[str, dict]:
    """Each named (x table, y table): mean(x) - mean(y) on the same entity draws (intersection)."""
    out = {}
    for name, (x, y) in pairs.items():
        if x and y:
            out[name] = brief(fboot({"x": x, "y": y}, {"d": lambda d: d["x"] - d["y"]})["d"], "p_two")
    return out


# ------------------------------------------------------------------ transfer model (v4.2 §9)
ITEM_COLS = ["class_proper", "class_common", "same_string", "jaccard", "n_tok", "translatable", "convergence",
             "parent_lpi"]
LANG_COLS = ["bridge_width", "same_script", "indo_european"]
IE_CODES = set(LG.MAP_GROUPS["Germanic and Romance"] + LG.MAP_GROUPS["Slavic"] + LG.MAP_GROUPS["Indo-Iranian"])


def _pref_paths(pattern: str) -> List[str]:
    return sorted(glob.glob(pattern), key=lambda q: (vm_of(q) not in PREFERRED_VMS,
                                                    PREFERRED_VMS.index(vm_of(q)) if vm_of(q) in PREFERRED_VMS else 0, q))


def merged_summary(m: str) -> Tuple[Optional[dict], Optional[str]]:
    """The model's Part G summary: the merged copy next to its VM results if there is one, else the newest geo*."""
    for p in _pref_paths(os.path.join(ROOT, "*", "x", "runs", "study", "*", m, "G", "summary.json")):
        return json.load(open(p, encoding="utf-8")), p
    for d in g_dirs(m):
        p = os.path.join(d, "summary.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8")), p
    return None, None


def _geo_rank(path: str) -> int:
    """geo -> 1, geo2 -> 2, geo10 -> 10 (the run number of a Part G folder; 0 if the name has another form)."""
    d = re.fullmatch(r"geo(\d*)", vm_of(path))
    return (int(d.group(1)) if d.group(1) else 1) if d else 0


def g_dirs(m: str) -> List[str]:
    """<root>/geo*/x/runs/study/geo*/G_<m>/G, newest Part G run first (geo2 carries the attention-sink fix).
    Ordered by the run number, not by the path string: a reverse string sort put 'geo\\' before 'geo2' on Windows
    (backslash > '2'), so Qwen's G2 distances came from the run without the fix."""
    return sorted(glob.glob(os.path.join(ROOT, "geo*", "x", "runs", "study", "geo*", f"G_{m}", "G")),
                  key=lambda p: (-_geo_rank(p), p))


def g5_data(m: str) -> Optional[dict]:
    summ, spath = merged_summary(m)
    if not summ or "G5" not in summ:
        return None
    items = summ["G5"]["items"]
    out = {"items": items, "lookup": {(it["relation"], str(it["value"]).lower(), it["lang"]): i
                                      for i, it in enumerate(items)},
           "peak": int(summ["G1"]["bridge_peak_layer"]), "bridge": summ["G1"]["mean_raw"]["bridge"], "summary": spath,
           "ranks": None, "ranks_path": None}
    for d in g_dirs(m):
        pr, pi = os.path.join(d, "g5_ranks.npz"), os.path.join(d, "g5_items.json")
        if not (os.path.exists(pr) and os.path.exists(pi)):
            continue
        gi = json.load(open(pi, encoding="utf-8"))
        gi = gi if isinstance(gi, list) else gi.get("items", [])
        if len(gi) == len(items) and all((a["relation"], a["value"], a["lang"]) == (b["relation"], b["value"], b["lang"])
                                         for a, b in zip(gi, items)):
            out["ranks"], out["ranks_path"] = np.load(pr)["rank_last"], pr
            break
    return out


def lang_feats(l: str, bridge: dict) -> dict:
    code = LG.NLLB.get(l)
    w = (bridge.get(code) or {}).get("width")
    return {"bridge_width": float(w) if w is not None else None,
            "same_script": float(LG.SCRIPT.get(l) == LG.SCRIPT["en"]), "indo_european": float(code in IE_CODES)}


def transfer_units(S: Store, m: str, g5: dict, langs: Sequence[str]) -> Tuple[List[dict], Counter]:
    """One unit per (changed fact, template, language): outcome = F3 right in both worlds (paired); item features
    averaged over the two worlds' answers (a, b); language features of ℓ; parent LPI of the same rows."""
    g = t1_group(S, m)
    drops = Counter()
    if g is None:
        return [], drops
    splits = g[2].split("+")
    plpi = {}
    for sp in splits:
        for l in langs:
            for r in S.rows((m, "parent", sp), "F3", l):
                if r.get("lp_gold_l") is not None and r.get("lp_gold_en") is not None:
                    plpi[(r["fact_id"], r.get("template"), l, r.get("world"))] = r["lp_gold_l"] - r["lp_gold_en"]
    units = []
    for l in langs:
        with S.pinned(g):
            rows = S.rows(g, "F3", l)
        if not rows:
            continue
        try:
            pairs = M.pair_rows(rows, True)
        except ValueError:
            drops[f"{l}: incomplete pairing"] += len(rows)
            continue
        lf = lang_feats(l, g5["bridge"])
        for a, b in pairs:
            ii = [g5["lookup"].get((a["relation"], str(r["gold"]).lower(), l)) for r in (a, b)]
            if None in ii:
                drops["no G5 item for the answer"] += 1
                continue
            its = [g5["items"][i] for i in ii]
            pl = [plpi.get((r["fact_id"], r.get("template"), l, w)) for r, w in ((a, "A"), (b, "B"))]
            if None in pl:
                drops["no parent row"] += 1
                continue
            cls = M.answer_class(a)
            u = {"y": float(bool(a.get("correct")) and bool(b.get("correct"))), "entity": a.get("entity"),
                 "lang": l, "model": m, "class_proper": float(cls == "proper"), "class_common": float(cls == "common"),
                 "same_string": float(np.mean([str(it["label"]).strip().casefold() == str(it["value"]).strip().casefold()
                                               for it in its])),
                 "jaccard": float(np.mean([it["jaccard"] for it in its])),
                 "n_tok": float(np.mean([it["n_tok"] for it in its])),
                 "translatable": float(np.mean([bool(it["translatable"]) for it in its])),
                 "convergence": (float(np.mean([1.0 / max(float(g5["ranks"][i, g5["peak"]]), 1.0) for i in ii]))
                                 if g5["ranks"] is not None else None),
                 "parent_lpi": float(np.mean(pl))}
            u.update(lf)
            units.append(u)
    return units, drops


def fit_transfer(units: List[dict], base_cols: Sequence[str] = ()) -> Dict:
    """Logistic regression of the paired F3 outcome on the standardised predictors, entity-clustered SEs; odds ratios
    per 1 SD with Wald CIs and one-sided p; deviance explained by the item-level and the language-level blocks."""
    import statsmodels.api as sm
    from scipy.stats import chi2, norm
    cols_all = list(base_cols) + ITEM_COLS + LANG_COLS
    notes = []
    cols = []
    for c in cols_all:
        if all(u.get(c) is None for u in units):
            notes.append(f"{c}: not available for these units (dropped)")
        else:
            cols.append(c)
    keep = [u for u in units if all(u.get(c) is not None and math.isfinite(u[c]) for c in cols)]
    if len(keep) < len(units):
        notes.append(f"{len(units) - len(keep)} units without every predictor dropped")
    if len(keep) < 50:
        return {"status": f"not computable: {len(keep)} units"}
    X = np.array([[u[c] for c in cols] for u in keep], dtype=float)
    y = np.array([u["y"] for u in keep])
    ents = {e: i for i, e in enumerate(sorted({u["entity"] for u in keep}))}
    grp = np.array([ents[u["entity"]] for u in keep])
    sd = X.std(0)
    const = [c for c, s in zip(cols, sd) if not s > 0]
    if const:
        notes.append("constant over these units (dropped): " + ", ".join(const))
    cols = [c for c, s in zip(cols, sd) if s > 0]
    X = X[:, sd > 0]
    Z = (X - X.mean(0)) / X.std(0)

    def glm(cs, robust=False):
        ix = [cols.index(c) for c in cs if c in cols]
        Xc = sm.add_constant(Z[:, ix], has_constant="add") if ix else np.ones((len(y), 1))
        mod = sm.GLM(y, Xc, family=sm.families.Binomial())
        return mod.fit(cov_type="cluster", cov_kwds={"groups": grp}) if robust else mod.fit()
    base = [c for c in base_cols if c in cols]
    items = [c for c in ITEM_COLS if c in cols]
    lang = [c for c in LANG_COLS if c in cols]
    full = glm(cols, robust=True)
    b, se = np.asarray(full.params)[1:], np.asarray(full.bse)[1:]
    ors = {}
    for c, bi, si in zip(cols, b, se):
        z = bi / si if si > 0 else NAN
        ors[c] = {"or": math.exp(bi), "lo": math.exp(bi - 1.959964 * si), "hi": math.exp(bi + 1.959964 * si),
                  "z": z, "p_greater": float(norm.sf(z)), "p_less": float(norm.cdf(z)),
                  "p_two": float(2 * norm.sf(abs(z))), "sd": float(X[:, cols.index(c)].std())}
    d0 = glm(base).deviance
    dev = {"base": d0, "base_terms": ["intercept"] + base, "full": full.deviance}
    di, dl = glm(base + items).deviance, glm(base + lang).deviance

    def ex(d):
        return (d0 - d) / d0 if d0 > 0 else NAN
    dev.update(explained_full=ex(full.deviance), explained_item_block_alone=ex(di),
               explained_language_block_alone=ex(dl), explained_item_block_unique=ex(full.deviance) - ex(dl),
               explained_language_block_unique=ex(full.deviance) - ex(di))
    spell = [c for c in ("same_string", "jaccard") if c in cols]
    lr = None
    if spell:
        d_wo = glm([c for c in cols if c not in spell]).deviance
        lr = {"terms": spell, "lr": d_wo - full.deviance, "df": len(spell),
              "p": float(chi2.sf(d_wo - full.deviance, len(spell))),
              "note": "secondary: likelihood-ratio test of the spelling block (not cluster-robust)"}
    return {"n_units": int(len(y)), "n_entities": len(ents), "outcome_rate": float(y.mean()), "odds_ratios": ors,
            "deviance": dev, "spelling_block_lr": lr, "predictors": cols, "notes": notes,
            "item_block": items, "language_block": lang}


def transfer_model(units_by_model: Dict[str, List[dict]], drops: Dict[str, Counter]) -> Dict:
    out = {"definition": "v4.2 §9: per model, item-level logistic regression on T1 (P1+P2). Outcome: F3 right in "
                         "both worlds, per (changed fact, template, language). Predictors (z-scored; OR per 1 SD): "
                         "answer class (proper, common vs year), same string as EN, token Jaccard, target token count "
                         "(G5a/b), base translatability (G5c), name convergence at the bridge peak (G5d: 1 / rank of "
                         "the right value, last-token states), bridge width (G1), same script as EN, Indo-European, "
                         "parent LPI. Item features are the mean over the two worlds' answers. Standard errors "
                         "clustered by entity. Pooled fit: both models, a model indicator in the base.",
           "per_model": {}, "pooled": {}, "drops": {m: dict(c) for m, c in drops.items()}}
    for scope, langs in (("main", MAIN), ("test", TEST)):
        for m, us in units_by_model.items():
            sub = [u for u in us if u["lang"] in langs]
            out["per_model"].setdefault(m, {})[scope] = fit_transfer(sub)
        ms = sorted(units_by_model)
        if len(ms) > 1:
            pooled = []
            for m in ms:
                for u in units_by_model[m]:
                    if u["lang"] in langs:
                        pooled.append(dict(u, **{f"model_{x}": float(m == x) for x in ms[1:]}))
            out["pooled"][scope] = fit_transfer(pooled, [f"model_{x}" for x in ms[1:]])
    return out


# ------------------------------------------------------------------ Part G (H12, H14, H17) and Part M (H4, H8)
def g2_dist(m: str) -> Tuple[Optional[dict], Optional[str]]:
    for d in g_dirs(m):
        p = os.path.join(d, "g2_distances.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            return {k: z[k] for k in z.files}, p
    return None, None


def _p_from(bs: Sequence[float], null: float = 0.0) -> Dict[str, float]:
    return M._pvals(np.asarray(bs, dtype=float), null)


def h12_draws(gq: dict, gl: dict, G) -> Optional[List[float]]:
    """The bootstrap draws of geometry.h12 (geometry._boot_two, same generator and order), for its p-value."""
    tq, tl = gq["summary"].get("G3", {}).get("tasks", {}), gl["summary"].get("G3", {}).get("tasks", {})
    common = sorted(k for k in tq if k in tl and tq[k].get("no_en_zh") and tl[k].get("no_en_zh")
                    and "mid_items" in tq[k] and "mid_items" in tl[k])
    if not common:
        return None
    xs = {k: np.asarray(tq[k]["mid_items"]["zh"], dtype=float) for k in common}
    ys = {k: np.asarray(tl[k]["mid_items"]["zh"], dtype=float) for k in common}
    rng = np.random.RandomState(G.BOOT_SEED)
    bs = []
    for _ in range(G.BOOT_DRAWS):
        bx = {t: xs[t][rng.randint(0, len(xs[t]), len(xs[t]))] for t in common}
        by = {t: ys[t][rng.randint(0, len(ys[t]), len(ys[t]))] for t in common}
        bs.append(float(np.mean([bx[t].mean() for t in common]) - np.mean([by[t].mean() for t in common])))
    return bs


def h17_draws(gs: Dict[str, dict], t1: Dict[str, Dict[str, float]], G) -> Optional[List[float]]:
    """The bootstrap draws of geometry.h17 (over languages; same generator and order), for its p-value."""
    pts = []
    for key, g in gs.items():
        if key not in t1:
            continue
        br = g["summary"]["G1"]["mean_raw"]["bridge"]
        for lang, a in t1[key].items():
            code = lang if "_" in lang else LG.NLLB.get(lang)
            if code in br and a is not None and br[code].get("width") is not None:
                pts.append((lang, key, float(br[code]["width"]), float(a)))
    if len(pts) < 3:
        return None
    langs = sorted({p[0] for p in pts})
    rng = np.random.RandomState(G.BOOT_SEED)
    bs = []
    for _ in range(G.BOOT_DRAWS):
        dl = [langs[i] for i in rng.randint(0, len(langs), len(langs))]
        sub = [p for l in dl for p in pts if p[0] == l]
        r = G.spearman([p[2] for p in sub], [p[3] for p in sub])
        if math.isfinite(r):
            bs.append(r)
    return bs


def part_g(t1_tn: Dict[str, Dict[str, float]], perms: int, log: Callable[[str], None]) -> Dict:
    from xl.study import geometry as G
    out: Dict[str, object] = {"sources": {}}
    l2v = json.load(open(os.path.join(REPO, "data_study", "ext", "lang2vec_distances.json"), encoding="utf-8"))
    gs, post = {}, {}
    for m in sorted(set(MAIN_MODELS) | set(t1_tn)):
        summ, sp = merged_summary(m)
        if summ is None:
            continue
        gs[m] = {"summary": summ}
        out["sources"][m] = {"summary": sp}
        if m in MAIN_MODELS:
            dist, dp = g2_dist(m)
            out["sources"][m]["g2_distances"] = dp
            if dist is not None and "G1" in summ:
                t0 = time.process_time()
                post[m] = G.posthoc_model({"summary": summ, "dist": dist}, l2v, perms=perms)
                log(f"  Part G post-hoc {m}: {time.process_time() - t0:.0f}s CPU")
    # H14: Mantel at the bridge peak vs lang2vec genetic distance, per main model; partial Mantel for script
    h14 = G.h14(post) if post else {"not_run": "no G2 distances"}
    partial = {}
    for m, p in post.items():
        pk = p["tree_layers"]["peak"]
        partial[m] = {"layer": pk}
        for metric in ("cka_mean", "cen_mean"):
            if metric in p["partial"]:
                fs, sf = p["partial"][metric]["family|script"][pk], p["partial"][metric]["script|family"][pk]
                partial[m][metric] = {
                    "mantel_genetic": {k: p["mantel"][metric]["genetic"][pk].get(k) for k in ("r", "p", "p_two")},
                    "mantel_script": {k: p["mantel"][metric]["script"][pk].get(k) for k in ("r", "p", "p_two")},
                    "family_given_script": {k: fs.get(k) for k in ("r", "p")},
                    "script_given_family": {k: sf.get(k) for k in ("r", "p")},
                    "family_survives_script": bool(fs.get("r") is not None and fs["r"] > 0 and fs["p"] < 0.05)}
    out["h14"], out["h14_partial"] = h14, partial
    out["perms"] = perms
    # H12 (final from Part G)
    if "q7" in gs and "l8" in gs:
        r = G.h12(gs["q7"], gs["l8"])
        bs = h12_draws(gs["q7"], gs["l8"], G)
        if bs is not None and "ci" in r:
            r["draws_ci_check"] = [_pct(np.asarray(bs), 2.5), _pct(np.asarray(bs), 97.5)]
            r.update(_p_from(bs))
        out["h12"] = r
    # H17: the two main models (v4.2 pooling rule), main languages primary; all test languages, and every model with
    # T1 tn and a Part G summary (Part D breadth models), secondary
    for scope, langs, ms in (("main", MAIN, MAIN_MODELS), ("test", TEST, MAIN_MODELS), ("all_models", MAIN, None)):
        t1 = {m: {l: v for l, v in d.items() if l in langs} for m, d in t1_tn.items()
              if m in gs and d and (ms is None or m in ms)}
        if scope == "all_models" and set(t1) <= set(MAIN_MODELS):
            continue
        r = G.h17({m: gs[m] for m in t1}, t1)
        bs = h17_draws({m: gs[m] for m in t1}, t1, G)
        if bs:
            r["draws_ci_check"] = [_pct(np.asarray(bs), 2.5), _pct(np.asarray(bs), 97.5)]
            r.update(_p_from(bs))
        out[f"h17_{scope}"] = r
    return out


def _result_vms() -> List[str]:
    return sorted({os.path.relpath(p, ROOT).split(os.sep)[0]
                   for p in glob.glob(os.path.join(ROOT, "*", "x", "runs", "study", "*", "study*.json"))},
                  key=lambda v: (v not in PREFERRED_VMS, v))


def all_vm_results() -> Dict[str, Tuple[str, object]]:
    """key -> (vm, value) over every VM's study*.json (31 Dec folders first)."""
    out = {}
    for vm in _result_vms():
        for k, v in results(vm).items():
            out.setdefault(k, (vm, v))
    return out


def vm_result_with(key: str, field: str) -> Optional[Tuple[str, dict]]:
    """(vm, value) of the first VM whose results[key] carries field. The same key can be written by several VMs with
    different contents (q7:M7-overlap: q7-abl has the overlap matrix only, q7-core also h8_T1)."""
    for vm in _result_vms():
        v = results(vm).get(key)
        if isinstance(v, dict) and v.get(field) is not None:
            return vm, v
    return None


def h4_draws(X, rows: List[dict], nb: int, ks: Sequence[int], thresh: float = 0.9) -> Dict:
    """mech.h4_statistic's statistic on metrics.boot_stats with the draws kept (for a p-value against 0.33)."""
    ks = sorted(ks)
    tables = {str(k): X.entity_table([r for r in rows if r["side"] == "upper" and r["k"] == k and r["q_lang"] == "en"],
                                     "correct") for k in ks}

    def stat(mm):
        full, best = mm[str(ks[0])], 0.0
        for k in ks:
            if not full or mm[str(k)] / full < thresh:
                break
            best = k / nb
        return best
    return M.boot_stats(tables, {"h4": stat}, keep=True)["h4"]


def h8_draws(X, cmap, mask, draws: int = 2000) -> np.ndarray:
    """The bootstrap ratios of mech.h8_statistic (same generator, order and arithmetic), for a p-value against 1."""
    import torch
    tot, ex = float(cmap.sum()), X.expected_random_share(cmap, mask)
    rng = np.random.default_rng(X.SEED)
    bs = np.zeros(draws)
    for l in range(cmap.shape[0]):
        idx = torch.nonzero(mask[l]).flatten().numpy()
        if len(idx) == 0:
            continue
        v = cmap[l].numpy()[idx]
        bs += v[rng.integers(0, len(idx), size=(draws, len(idx)))].sum(1)
    return bs / tot / ex if tot > 0 and ex > 0 else np.full(draws, NAN)


def part_m(R: Dict[str, Tuple[str, object]], log: Callable[[str], None]) -> Dict:
    """H4 (M8 depth) and H8 (EN LAPE overlap) per model: the VM numbers as run, recomputed from the saved rows / maps
    with xl.study.mech, and their bootstrap draws (replicated) for a p-value."""
    from xl.study import mech as X
    import torch
    out = {}
    for m in sorted({k.split(":")[0] for k in R} | set(MAIN_MODELS)):
        e = {}
        # H4
        vm8 = None
        for k in (f"{m}:M:T1b", f"{m}:M:T1"):
            if k in R and isinstance(R[k][1], dict) and "M8" in R[k][1]:
                vm8 = (R[k][0], k, R[k][1]["M8"]); break
        name = next((n for n in sorted(files()) if M8_RE.match(n) and M8_RE.match(n).group("m") == m
                     and M8_RE.match(n).group("arm") == "T1"), None)
        h4 = {"as_run": {"vm": vm8[0], "key": vm8[1], **(vm8[2].get("h4") or {})} if vm8 else None}
        if name:
            R_ = _repairs()
            rows = R_.load_rows(files()[name], key=lambda r: (r.get("fact_id"), r.get("world"), r.get("q_lang"),
                                                               r.get("template"), r.get("side"), r.get("k")))
            ks = sorted({int(r["k"]) for r in rows if r.get("side") == "upper"})
            nb = int(vm8[2]["nb"]) if vm8 and vm8[2].get("nb") else max(ks)
            rec = X.h4_statistic(rows, nb, ks)
            bs = h4_draws(X, rows, nb, ks)
            h4.update(recomputed=rec, file=name, vm=vm_of(files()[name]), ks=ks, nb=nb,
                      p_greater_033=_p_from(bs["samples"], 0.33)["p_greater"],
                      draws_ci_check=[bs["lo"], bs["hi"]])
        e["h4"] = h4
        # H8
        ov = vm_result_with(f"{m}:M7-overlap", "h8_T1")
        h8 = {"as_run": dict(ov[1]["h8_T1"], vm=ov[0], key=f"{m}:M7-overlap") if ov else None}
        cm = _pref_paths(os.path.join(ROOT, "*", "x", "runs", "study", "*", m, "mech", f"{m}_T1_m6.npz"))
        lp = _pref_paths(os.path.join(ROOT, "*", "x", "runs", "study", "*", m, "G", "lape_sets.json")) + \
            [os.path.join(d, "lape_sets.json") for d in g_dirs(m) if os.path.exists(os.path.join(d, "lape_sets.json"))]
        if cm and lp:
            cmap = torch.from_numpy(np.load(cm[0])["cmap"].astype(np.float32))
            nb, dff = cmap.shape
            sets = X.load_lape(lp[0], nb)
            if "en" in sets:
                mask = X.lape_mask(sets["en"], nb, dff)
                rec = X.h8_statistic(cmap, mask)
                r = h8_draws(X, cmap, mask)
                h8.update(recomputed=rec, cmap=cm[0], lape=lp[0], p_greater_1=_p_from(r, 1.0)["p_greater"],
                          draws_ci_check=[_pct(r, 2.5), _pct(r, 97.5)])
        e["h8"] = h8
        if h4.get("recomputed") or h4.get("as_run") or h8.get("recomputed") or h8.get("as_run"):
            out[m] = e
    log("  Part M (H4, H8) done")
    return out


def dw_by_depth(R: Dict[str, Tuple[str, object]], m: str) -> Optional[Dict]:
    """ΔW per depth third from M6 (Frobenius norm of the T1 weight change per block, all modules)."""
    for k in (f"{m}:M:T1b", f"{m}:M:T1"):
        v = R.get(k)
        if v and isinstance(v[1], dict) and isinstance(v[1].get("M6"), dict) and v[1]["M6"].get("per"):
            per, nb = v[1]["M6"]["per"], int(v[1]["M6"].get("nb") or 0)
            nb = nb or (max(int(p["layer"]) for p in per) + 1)
            e = np.zeros(nb)
            for p in per:
                e[int(p["layer"])] += float(p.get("fro") or 0.0) ** 2
            thirds = [e[: nb // 3].sum(), e[nb // 3: 2 * nb // 3].sum(), e[2 * nb // 3:].sum()]
            tot = sum(thirds)
            return {"source": f"{v[0]}: {k} M6", "measure": "share of the squared Frobenius norm of ΔW (all "
                    "modules) per depth third, no CI (one trained state)", "bottom": thirds[0] / tot,
                    "middle": thirds[1] / tot, "top": thirds[2] / tot}
    return None


# ------------------------------------------------------------------ C2 (edit benchmark) cells
C2_METRICS = ("efficacy", "paraphrase", "gen_em", "gen_judge", "locality_gen")


def c2_block(repairs: dict) -> Dict:
    R_ = _repairs()
    out = {}
    # every copy: the as-run file (folder rule) plus shadowed copies, so a Part D rerun is reported next to the original
    copies = [(n, p, False) for n, p in files().items()] + \
             [(n, p, True) for n, ps in _SHADOWED.items() for p in ps]
    for n, p, shadowed in sorted(copies):
        d = C2_RE.match(n)
        if not d:
            continue
        rows = R_.load_rows(p, key=R_.c2_key)
        by = defaultdict(list)
        for r in rows or []:
            by[r.get("lang")].append(r)
        cell = {"vm": vm_of(p), "langs": {}}
        for l in lang_sorted(by):
            cell["langs"][l] = {k: R_.case_cell(by[l], k) for k in C2_METRICS}
        arm = d["arm"]
        if d["m"] == "l8" and vm_of(p) == "l8-abl" and arm in ("C2_FT-EN", "C2_TT"):
            cell["status"] = ("R5: " + str((repairs.get("R5") or {}).get("report_until_rerun", "")) +
                              " (as run shown; efficacy / paraphrase / locality are invalid; see the post-hoc rerun)")
        elif d["m"] == "l8" and vm_of(p) not in PREFERRED_VMS and arm in ("C2_FT-EN", "C2_TT", "C2_translate-train"):
            cell["status"] = ("post-hoc correction (R5): rerun with the parent reference filled before training "
                              "(study_jobs.s_c2_train + reference_check)")
            if shadowed:
                arm = f"{arm} [post-hoc R5 rerun, {vm_of(p)}]"
        elif shadowed:
            continue
        out.setdefault(d["m"], {})[arm] = cell
    note = (repairs.get("R4") or {}).get("official_from_saved_rows")
    return {"definition": "BMIKE-53 zsRE (500 edits x languages): mean over edits per language, edit-clustered "
                          "bootstrap (study_repairs.case_cell)",
            "locality_official": note, "models": out}


# ------------------------------------------------------------------ Part D (v5 §4): parsers of the D2-D7 outputs
# Training languages per arm (xl/study/train.py ARMS; T7 = RD-K4 = xl/ctw_rd.py KSETS[4]); 'held out' = the others.
SEEN = {"T1": ("en",), "T3": ("ru",), "T7": ("en", "ru", "de", "ja"), "T7HI": ("en", "ru", "de", "ja", "hi"),
        "T10-all": ("en", "de", "tr", "ru", "hi", "zh", "as")}
D6_ARMS = ("T7", "T7HI", "T10-all")
D4_PAIRS = (("T1", "parent"), ("T7", "parent"), ("T7", "T1"), ("T3", "T1"), ("T7HI", "T1"), ("T10-all", "T1"),
            ("T7HI", "T7"))
H11_BAND = 0.10                                # v4.2: CI inside ±10 points
H18_MIN = 3.0                                  # v4.2: point >= 3 points
_RAW: Dict[str, List[dict]] = {}
PART_D_RE = re.compile(r"^[a-z0-9]+_(?:d2h1|d2|d4|m10|ecl)_|^[a-z0-9]+_[a-z0-9]+_[^_]+_(?:m1|m7abl|m8|m9)$")


def raw_rows(name: str) -> List[dict]:
    """Every field of a Part D pred file (D2 / D4 / M4 / M7 / M9 / M10 / D7 rows: the slim battery reader keeps the
    battery fields only). Small files; cached for the run (run() clears the cache)."""
    if name not in _RAW:
        rows: List[dict] = []
        p = files().get(name)
        if p:
            with gzip.open(p, "rb") as f:
                for line in f:
                    if line.strip():
                        try:
                            rows.append(_loads(line))
                        except ValueError:          # NaN literals
                            rows.append(json.loads(line))
        _RAW[name] = rows
    return _RAW[name]


def d_results(R: Dict[str, Tuple[str, object]], part: str) -> Dict[str, Dict[str, Tuple[str, dict]]]:
    """{model: {arm: (vm, value)}} of the VM summaries '<m>:<part>:<arm>' (e.g. q7:D2:T1; arm '' for '<m>:<part>')."""
    out: Dict[str, Dict[str, Tuple[str, dict]]] = {}
    for k, (vm, v) in R.items():
        p = k.split(":")
        if len(p) >= 2 and p[1] == part and isinstance(v, dict):
            out.setdefault(p[0], {})[":".join(p[2:])] = (vm, v)
    return out


def _etab(rows: Iterable[dict], key) -> Dict[str, float]:
    """mech.entity_table without torch: entity -> mean over its (fact, language) cells of the cell mean of key."""
    per, ent = defaultdict(list), {}
    for r in rows:
        v = key(r) if callable(key) else r.get(key)
        if v is None:
            continue
        v = float(v)
        if not math.isfinite(v):
            continue
        f = (r.get("fact_id"), r.get("q_lang"))
        per[f].append(v)
        ent[f] = r.get("entity", f)
    e = defaultdict(list)
    for f, vs in per.items():
        e[ent[f]].append(float(np.mean(vs)))
    return {k: float(np.mean(v)) for k, v in e.items()}


def _mean_ci(tab: Dict[str, float], p: Optional[str] = None, null: float = 0.0) -> Optional[dict]:
    """Entity-clustered mean of one entity table (metrics.boot_mean on fboot's draws)."""
    if not tab:
        return None
    return brief(fboot({"x": tab}, {"m": lambda d: d["x"]}, nulls={"m": null})["m"], p)


def _bridge(arms: Dict[str, Tuple[str, dict]]) -> Optional[int]:
    return next((v.get("bridge_layer") for _, v in arms.values() if v.get("bridge_layer") is not None), None)


# ---- D2
def _d2_test(x: dict) -> dict:
    e = {k: x.get(k) for k in ("status", "valid", "chosen", "n_test_unsaid", "n_test_correct", "n_placebo")}
    for k in ("rescue", "placebo", "net_rescue", "flip", "rescue_to_en", "placebo_donor", "rescue_src_correct"):
        e[k] = brief(x.get(k)) if isinstance(x.get(k), dict) else x.get(k)
    e["by_lang"] = {l: {"n_unsaid": d.get("n_unsaid"), "n_correct": d.get("n_correct"),
                        "net_rescue": brief(d.get("net_rescue")), "flip": brief(d.get("flip"))}
                    for l, d in (x.get("by_lang") or {}).items() if isinstance(d, dict)}
    return e


def d2_recompute(rows: List[dict]) -> Dict[str, dict]:
    """Per causal test from the per-item rows: net rescue (unsaid items: rescued - placebo) and flip (correct items),
    entity-clustered; a check on the VM summary (same definitions: mech.d2_causal)."""
    out = {}
    for t in sorted({r.get("test") for r in rows if r.get("test")}):
        u = [r for r in rows if r.get("test") == t and r.get("set") == "unsaid"]
        c = [r for r in rows if r.get("test") == t and r.get("set") == "correct"]
        layer = next((r.get("layer") for r in rows if r.get("test") == t), None)
        out[t] = {"layer": layer, "net_rescue": _mean_ci(_etab(u, "net"), "p_greater"),
                  "flip": _mean_ci(_etab(c, "flipped")), "n_unsaid": len(u), "n_correct": len(c)}
    return out


def d2_h1_recompute(rows: List[dict], langs: Optional[Sequence[str]] = None) -> Optional[dict]:
    """mech.d2_h1's pooled H1 from its label rows: entity mean of 'unsaid' over the F3-failed (fact, language) rows of
    the pooled languages (the VM summary's pooled.langs; default: every language but EN); one-sided p against 0.5.
    The label rows can hold more languages than the pool (T3: tr, fr, es, zh-Hant)."""
    keep = (lambda l: l in langs) if langs is not None else (lambda l: l != "en")
    pool = [r for r in rows if keep(r.get("q_lang")) and r.get("f3_wrong")]
    r = _mean_ci(_etab(pool, "unsaid"), "p_greater", 0.5)
    if r:
        r["n_f3_wrong"] = len(pool)
    return r


def part_d2(R: Dict[str, Tuple[str, object]]) -> Optional[Dict]:
    D = d_results(R, "D2")
    if not D:
        return None
    out = {"definition": "v5 §4 D2 (mech.d2_labels / d2_h1 / d2_causal), as run on the VMs; 'recomputed' = from the "
                         "per-item rows here. H1 behavioural: found = F4 right (paired), unsaid = found and F3 wrong; "
                         "share = entity mean of unsaid over F3-failed (fact, language) rows, non-EN languages pooled. "
                         "Causal tests (world-A state; layer chosen on dev entities: largest rescue - flip with flip "
                         "<= 5%; 'no valid layer' = no layer met the flip rule, numbers shown for the best one): "
                         "net rescue = rescued - placebo per unsaid test item; flip = correct test items broken",
           "models": {}}
    for m in sorted(D):
        for arm, (vm, v) in sorted(D[m].items()):
            e: Dict[str, object] = {"vm": vm}
            h = v.get("h1")
            if isinstance(h, dict) and h.get("pooled"):
                p = h["pooled"]
                e["h1"] = {"pooled": dict(brief(p.get("unsaid_share")) or {}, langs=p.get("langs"),
                                          n_f3_wrong=p.get("n_f3_wrong"), h1_supported=p.get("h1_supported")),
                           "by_lang": {l: {"unsaid_share": brief(d.get("unsaid_share")), "n": d.get("n"),
                                           "n_f3_wrong": d.get("n_f3_wrong"), "n_unsaid": d.get("n_unsaid"),
                                           "found_rate": brief(d.get("found_rate")), "f3": brief(d.get("f3"))}
                                       for l, d in (h.get("by_lang") or {}).items() if isinstance(d, dict)},
                           "n_by_kind": h.get("n_by_kind")}
                rows = raw_rows(f"{m}_d2h1_{arm}")
                if rows:
                    e["h1"]["recomputed_pooled"] = d2_h1_recompute(rows, p.get("langs"))
            c = v.get("causal")
            if isinstance(c, dict) and isinstance(c.get("tests"), dict):
                e["causal"] = {t: _d2_test(x) for t, x in c["tests"].items() if isinstance(x, dict)}
                e.update(src_lang=c.get("src_lang"), counts=c.get("counts"), skipped=c.get("skipped"),
                         label_agreement=c.get("label_agreement"), n_dev_entities=c.get("n_dev_entities"))
                rows = raw_rows(f"{m}_d2_{arm}")
                if rows:
                    e["recomputed"] = d2_recompute(rows)
            out["models"].setdefault(m, {})[arm] = e
    return out


# ---- D4 and H7
def _d4_cmp(ra: List[dict], rb: List[dict], layer, key: str = "diff", overlap: float = 0.8) -> Optional[dict]:
    """mech.d4_compare at one block without torch: same entities (overlap >= 0.8) -> paired entity bootstrap on the
    common entities; otherwise metrics.boot_two_sample. a - b, two-sided p."""
    ta = _etab([r for r in ra if r.get("layer") == layer], key)
    tb = _etab([r for r in rb if r.get("layer") == layer], key)
    if not ta or not tb:
        return None
    ov = len(set(ta) & set(tb)) / max(1, min(len(ta), len(tb)))
    if ov >= overlap:
        r = brief(fboot({"a": ta, "b": tb}, {"d": lambda d: d["a"] - d["b"]})["d"], "p_two")
        r["paired"] = True
    else:
        b = M.boot_two_sample(ta, tb)
        r = {"est": b["est"], "lo": b["lo"], "hi": b["hi"], "n_a": b["n_x"], "n_b": b["n_y"], "p": b.get("p_two"),
             "paired": False}
    return r


def part_d4(R: Dict[str, Tuple[str, object]]) -> Optional[Dict]:
    D = d_results(R, "D4")
    if not D:
        return None
    out = {"definition": "v5 §4 D4 (mech.d4_fact_clustering): per item and block, s_fact = mean cosine to the same "
                         "fact in other languages, s_lang = to other facts in the same language, diff = s_fact - "
                         "s_lang (> 0: the item groups by fact), nn_fact = nearest other item is the same fact. "
                         "'at_bridge' = the bridge-peak block (Part G). compare: a - b of the entity mean of diff "
                         "per block (mech.d4_compare: paired on common entities if they overlap >= 80%, else "
                         "two-sample), on the question languages both arms have",
           "models": {}}
    for m in sorted(D):
        arms, bl = D[m], _bridge(D[m])
        mo: Dict[str, object] = {"bridge_layer": bl, "arms": {}, "compare": {}}
        for arm, (vm, v) in sorted(arms.items()):
            cc = v.get("curves_ci") or {}
            m4 = v.get("m4") or {}
            mo["arms"][arm] = {
                "vm": vm, "langs": v.get("langs"), "missing_langs": v.get("missing_langs"),
                "n_facts": v.get("n_facts"), "n_items": v.get("n_items"),
                "at_bridge": {k: brief(x[bl]) for k, x in cc.items()
                              if bl is not None and isinstance(x, list) and len(x) > bl and isinstance(x[bl], dict)},
                "diff_curve": (v.get("curves") or {}).get("diff"),
                "concept_bridge": {l: brief(x) for l, x in (m4.get("concept_bridge") or {}).items()
                                   if isinstance(x, dict)}}
        rows = {a: raw_rows(f"{m}_d4_{a}") for a in arms}
        for a, b in D4_PAIRS:
            if not rows.get(a) or not rows.get(b) or bl is None:
                continue
            common = {r["q_lang"] for r in rows[a]} & {r["q_lang"] for r in rows[b]}
            ra = [r for r in rows[a] if r["q_lang"] in common]
            rb = [r for r in rows[b] if r["q_lang"] in common]
            layers = sorted({r["layer"] for r in ra} & {r["layer"] for r in rb})
            curve = {str(l): _d4_cmp(ra, rb, l) for l in layers}
            mo["compare"][f"{a} - {b}"] = {"langs": sorted(common), "diff_at_bridge": curve.get(str(bl)),
                                           "nn_fact_at_bridge": _d4_cmp(ra, rb, bl, "nn_fact"),
                                           "diff_by_layer": curve}
        out["models"][m] = mo
    return out


def h7_pooled(R: Dict[str, Tuple[str, object]]) -> Optional[Dict]:
    """v4.2 H7: M4 concept alignment ('hit') at the bridge-peak block, T7 - T1, non-EN questions pooled (mech.
    h7_statistic on the Part D4 m4_concept rows); the main models pooled (mean over models, joint entity draws)."""
    D = d_results(R, "D4")
    tabs, per, ms = {}, {}, []
    for m in MAIN_MODELS:
        bl = _bridge(D.get(m) or {})
        r7, r1 = raw_rows(f"{m}_d4_T7_m4_concept"), raw_rows(f"{m}_d4_T1_m4_concept")
        if bl is None or not r7 or not r1:
            continue

        def sel(rows, bl=bl):
            return [r for r in rows if r.get("layer") == bl and r.get("q_lang") != "en"]
        t7, t1 = _etab(sel(r7), "hit"), _etab(sel(r1), "hit")
        if not t7 or not t1:
            continue
        ms.append(m)
        tabs[f"{m}|t7"], tabs[f"{m}|t1"] = t7, t1
        r = fboot({"t7": t7, "t1": t1}, {"h7": lambda d: d["t7"] - d["t1"], "t7": lambda d: d["t7"],
                                         "t1": lambda d: d["t1"]})
        per[m] = {"bridge_layer": bl, "h7": brief(r["h7"], "p_greater"), "T7": brief(r["t7"]), "T1": brief(r["t1"]),
                  "langs": sorted({x["q_lang"] for x in sel(r7)})}
    if not ms:
        return None
    stat = (lambda d: sum(d[f"{m}|t7"] - d[f"{m}|t1"] for m in ms) / len(ms))
    res = fboot(tabs, {"h7": stat}, "union" if len(ms) > 1 else "intersection")["h7"]
    return {"res": res, "per_model": per, "models": ms}


# ---- D5 (M10) and H18
def h18_stat(rows_by_ckpt: Sequence[List[dict]], fmt: str = "F3") -> Dict:
    """mech.h18_statistic with fboot (tested equal): 100 x (max over checkpoints of the non-EN effect share - the
    final one); effect share = entity mean of Δ (λ = ℓ) over non-EN rows / the same over EN rows, per checkpoint."""
    tables = {}
    for c, rows in enumerate(rows_by_ckpt):
        base = [r for r in rows if r.get("fmt") == fmt]
        tables[f"l{c}"] = M.entity_means(M.delta_values([r for r in base if r.get("q_lang") != "en"], "l"))
        tables[f"e{c}"] = M.entity_means(M.delta_values([r for r in base if r.get("q_lang") == "en"], "l"))
    C = len(rows_by_ckpt)

    def stat(d):
        es = np.broadcast_arrays(*[np.asarray(d[f"l{c}"] / d[f"e{c}"], dtype=float) for c in range(C)])
        return 100.0 * (np.max(np.stack(es), axis=0) - es[-1])
    r = fboot(tables, {"h18": stat})["h18"]
    full = {k: float(np.mean(list(v.values()))) if v else NAN for k, v in tables.items()}
    curve = [100 * full[f"l{c}"] / full[f"e{c}"] if full[f"e{c}"] else None for c in range(C)]
    fin = [x if x is not None and math.isfinite(x) else -1e9 for x in curve]
    r["es_curve"] = curve
    r["peak_index"] = int(np.argmax(fin)) if curve else None
    return r


def _h18_verdict(r: Optional[dict]) -> str:
    """v4.2 H18: point >= 3 points and CI lower bound > 0; refuted if the CI upper bound is below 3 points (the point
    rule cannot hold) or not above 0."""
    if not r or r.get("est") is None or not math.isfinite(_fin(r.get("lo"))):
        return "unclear"
    if r["est"] >= H18_MIN and r["lo"] > 0:
        return "supported"
    return "refuted" if (r["hi"] < H18_MIN or r["hi"] <= 0) else "unclear"


def _en_learned(pbs: Dict, steps: Sequence[int]) -> List[int]:
    """Checkpoints whose EN F3 paired accuracy CI lies above chance (the VM's paired_by_step)."""
    out = []
    for s in steps:
        c = (pbs.get(str(s)) or pbs.get(s) or {}).get("F3/en") or {}
        if c.get("lo") is not None and c.get("chance") is not None and c["lo"] > c["chance"]:
            out.append(s)
    return out


def part_d5(R: Dict[str, Tuple[str, object]]) -> Optional[Dict]:
    D = d_results(R, "M10")
    if not D:
        return None
    out = {"definition": "v5 §4 D5: M10 on the P1-A / P1-B checkpoints (every 20 steps), 100 facts, F3 and F4 in EN + "
                         "DE RU HI ZH AS, paired per step. H18 (v4.2): 100 x (max over checkpoints of the non-EN "
                         "effect share - the final one), effect share = entity mean Δ (λ = ℓ) non-EN / EN; supported "
                         "if the point >= 3 and the CI lower bound > 0. as_run = the VM's mech.h18_statistic; "
                         "recomputed = the same from the saved rows; from_en_learned = post-hoc correction (see its "
                         "status)", "models": {}}
    for m in sorted(D):
        for arm, (vm, v) in sorted(D[m].items()):
            e: Dict[str, object] = {"vm": vm}
            hr = v.get("h18") if isinstance(v.get("h18"), dict) else {}
            e["h18_as_run"] = dict(brief(hr, "p_greater") or {}, es_curve=hr.get("es_curve"),
                                   peak_index=hr.get("peak_index"), supported=hr.get("supported"))
            pbs = v.get("paired_by_step") or {}
            e["accuracy_by_step"] = {st: {k: {"acc": x.get("acc"), "lo": x.get("lo"), "hi": x.get("hi"),
                                              "chance": x.get("chance")} for k, x in d.items() if isinstance(x, dict)}
                                     for st, d in pbs.items() if isinstance(d, dict)}
            e["effect_share_by_step"] = {st: {l: {k: (x.get("est") if isinstance(x, dict) else x) for k, x in d.items()}
                                              for l, d in ls.items() if isinstance(d, dict)}
                                         for st, ls in (v.get("effect_share_by_step") or {}).items()
                                         if isinstance(ls, dict)}
            e["lpi_by_step"] = {st: {l: brief((d or {}).get("lpi")) for l, d in ls.items() if isinstance(d, dict)}
                                for st, ls in (v.get("lpi") or {}).items() if isinstance(ls, dict)}
            rows = raw_rows(f"{m}_m10_{arm}")
            by = defaultdict(list)
            for r in rows:
                if r.get("step") is not None:
                    by[int(r["step"])].append(r)
            steps = sorted(by)
            e["steps"] = steps
            if len(steps) >= 2:
                r = h18_stat([by[s] for s in steps])
                e["h18_recomputed"] = dict(brief(r, "p_greater"), es_curve=r["es_curve"], peak_index=r["peak_index"],
                                           peak_step=steps[r["peak_index"]] if r["peak_index"] is not None else None,
                                           verdict_ci=_h18_verdict(r))
                learned = _en_learned(pbs, steps)
                use = [s for s in steps if learned and s >= learned[0]]
                if len(use) >= 2:
                    r2 = h18_stat([by[s] for s in use])
                    e["h18_from_en_learned"] = dict(
                        brief(r2, "p_greater"), es_curve=r2["es_curve"], steps=use, verdict_ci=_h18_verdict(r2),
                        status=f"{POST_HOC}: checkpoints from the first one whose EN F3 paired accuracy CI lies above "
                               "chance (EN has learned the facts). Before that the EN effect is near 0 and the share "
                               "(a ratio) is unstable: as run, the maximum can be an early checkpoint where EN F3 is 0")
            out["models"].setdefault(m, {})[arm] = e
    return out


# ---- M9 (H15) and M7 deactivation
def h15_pooled(R: Dict[str, Tuple[str, object]]) -> Optional[Dict]:
    """v4.2 H15: M9 rescue of the say failures (v5: D2's unsaid items) minus the random-direction control, T1;
    entity mean of (rescued - rescued_random) per item, main models pooled."""
    D = d_results(R, "M9")
    tabs, per, ms = {}, {}, []
    for m in MAIN_MODELS:
        rows = raw_rows(f"{m}_{m}_T1_m9")
        if not rows:
            continue
        net = _etab(rows, lambda r: (r["rescued"] - r["rescued_random"])
                    if None not in (r.get("rescued"), r.get("rescued_random")) else None)
        if not net:
            continue
        ms.append(m)
        tabs[m] = net
        res = fboot({"r": _etab(rows, "rescued"), "x": _etab(rows, "rescued_random"), "n": net},
                    {"rescue": lambda d: d["r"], "random": lambda d: d["x"], "h15": lambda d: d["n"]}, "union")
        vm_v = (D.get(m) or {}).get("")
        per[m] = {"h15": brief(res["h15"], "p_greater"), "rescue": brief(res["rescue"]),
                  "random_rescue": brief(res["random"]), "n_items": len(rows),
                  "by_lang": {l: _mean_ci(_etab([r for r in rows if r["q_lang"] == l], "net"))
                              for l in lang_sorted({r["q_lang"] for r in rows})},
                  "as_run": dict(brief((vm_v[1].get("h15") or {}) if vm_v else None, "p_greater") or {},
                                 vm=vm_v[0] if vm_v else None)}
    if not ms:
        return None
    res = fboot({m: tabs[m] for m in ms}, {"h15": lambda d: sum(d[m] for m in ms) / len(ms)},
                "union" if len(ms) > 1 else "intersection")["h15"]
    return {"res": res, "per_model": per, "models": ms}


def part_m7abl(R: Dict[str, Tuple[str, object]]) -> Optional[Dict]:
    D = d_results(R, "M7abl")
    if not D:
        return None
    out = {"definition": "v5 §4 D4: M7 deactivation - T1 with its EN language neurons off (LAPE), T3 with its RU "
                         "neurons off; F3 accuracy of the world-A state, base vs ablated vs 3 random neuron sets of "
                         "the same size; effect = ablated - base, net = effect - random effect (entity-clustered)",
           "models": {}}
    for m in sorted(D):
        vm, v = D[m].get("", (None, {}))
        for arm, x in sorted(v.items()):
            if not isinstance(x, dict):
                continue
            e = {"vm": vm, "n_neurons": x.get("n_neurons"), "measure": x.get("measure")}
            e.update({k: brief(x.get(k)) for k in ("base", "ablated", "random", "effect", "random_effect",
                                                   "effect_minus_random") if isinstance(x.get(k), dict)})
            rows = raw_rows(f"{m}_{m}_{arm}_m7abl")
            if rows:
                e["by_lang"] = {l: {"effect": _mean_ci(_etab([r for r in rows if r["q_lang"] == l], "effect")),
                                    "net": _mean_ci(_etab([r for r in rows if r["q_lang"] == l], "net"))}
                                for l in lang_sorted({r["q_lang"] for r in rows})}
            out["models"].setdefault(m, {})[arm] = e
    return out


# ---- D6
def _arm_minus(m: str, a: str, b: str, langs: Sequence[str]) -> Optional[dict]:
    """Mean over langs of (a - b), F3, P1, entity draws shared; paired if both arms have paired tables for every
    language, else world A only."""
    if not langs:
        return None
    for vk in ("paired", "acc_A"):
        T = {}
        for arm in (a, b):
            for l in langs:
                t = TABLES.get(((m, arm, "P1"), "F3", l, vk, "correct"))
                if t:
                    T[f"{arm}|{l}"] = t
        if len(T) == 2 * len(langs):
            r = brief(fboot(T, {"d": lambda d: (sum(d[f"{a}|{l}"] - d[f"{b}|{l}"] for l in langs) / len(langs))},
                            "union" if len(langs) > 1 else "intersection")["d"], "p_two")
            r["kind"] = vk
            return r
    return None


def part_d6(cells: Dict[str, Dict]) -> Optional[Dict]:
    out = {"definition": "v5 §4 D6: T10-all (translate-train into every main language) and T7+HI (RD-K4 + Hindi, "
                         "K = 5) next to T7 (RD-K4), F3, P1, per language; seen = a training language of the arm "
                         "(seen_languages), held out = the others. minus_T1 / minus_T7: arm - T1 / T7 on shared "
                         "entity draws (paired where both arms have both worlds, else world A). seen_vs_held_out: "
                         "mean of (arm - T1) over the non-EN seen and over the held-out test languages",
           "seen_languages": {a: list(SEEN[a]) for a in D6_ARMS}, "models": {}}
    for m in sorted(cells):
        for arm in D6_ARMS:
            st = (cells[m].get(arm) or {}).get("P1") or {}
            blk = (st.get("formats") or {}).get("F3") or {}
            if not blk:
                continue
            per = {}
            for l in ["en"] + TEST:
                c = blk.get(l)
                if not c or c.get("acc") is None:
                    continue
                per[l] = {"seen": l in SEEN[arm], "acc": c.get("acc"), "lo": c.get("lo"), "hi": c.get("hi"),
                          "kind": c.get("kind", st.get("kind")), "tn": c.get("tn"), "tn_lo": c.get("tn_lo"),
                          "tn_hi": c.get("tn_hi"), "minus_T1": _arm_minus(m, arm, "T1", [l]),
                          "minus_T7": _arm_minus(m, arm, "T7", [l]) if arm != "T7" else None}
            seen = [l for l in TEST if l in SEEN[arm] and l in per]
            held = [l for l in TEST if l not in SEEN[arm] and l in per]
            out["models"].setdefault(m, {})[arm] = {
                "by_lang": per, "seen_non_en": seen, "held_out": held,
                "seen_vs_held_out": {"seen_minus_T1": _arm_minus(m, arm, "T1", seen),
                                     "held_out_minus_T1": _arm_minus(m, arm, "T1", held)}}
    return out if out["models"] else None


# ---- D7 (ECLeKTic) and H11
def _ecl_sources() -> Dict[str, str]:
    """fact_id ('ecl<q_id>') -> ECLeKTic source language (data_study/ext/eclektic.jsonl, the file the VMs used)."""
    p = os.path.join(REPO, "data_study", "ext", "eclektic.jsonl")
    out = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[f"ecl{d['q_id']}"] = d.get("source_lang")
    return out


def _d2_dev_entities(entities: Iterable[str], frac: float = 0.25, seed: int = M.SEED) -> set:
    """mech._d2_dev_entities (tested equal): the seeded dev-entity split of d2_causal."""
    ents = sorted(set(entities), key=str)
    random.Random(f"{seed}:d2dev").shuffle(ents)
    return set(ents[:int(round(frac * len(ents)))])


def ecl_tables(m: str, d7: Optional[dict], src: Dict[str, str]) -> Optional[Dict]:
    """ECLeKTic found share among F3 failures for one model (parent), from the D7 rows: F3 right per item from
    <m>_ecl_lpi ('correct' = d2's ct, checked against the D2 counts), unsaid items from <m>_d2_ecl_<source>. D2 rows
    exist for the TEST entities only (d2_causal saves test rows; its dev split is re-derived here and checked), so
    the entity-clustered tables cover the test entities; the all-entity share (counts, no CI) is given beside it.
    Items asked in EN are left out (found = the EN answer ranked first, so an EN item cannot be unsaid) and so is
    the source language (d2_causal skips it)."""
    lpi = raw_rows(f"{m}_ecl_lpi")
    if not lpi or not src:
        return None
    items, checks, all_u, all_f, sources = [], {}, 0, 0, []
    for s in sorted({src.get(r["fact_id"]) for r in lpi} - {None}):
        d2 = raw_rows(f"{m}_d2_ecl_{s}")
        counts = ((((d7 or {}).get("d2") or {}).get(s)) or {}).get("counts") or {}
        if not d2 or not counts:
            continue
        sources.append(s)
        rs = [r for r in lpi if src.get(r["fact_id"]) == s and r["q_lang"] != s]
        dev = _d2_dev_entities([r["entity"] for r in rs])
        tr = [r for r in d2 if r.get("test") == "transplant"]
        uns = {(r["fact_id"], r["q_lang"]) for r in tr if r.get("set") == "unsaid"}
        for l in sorted({r["q_lang"] for r in rs}):
            rl = [r for r in rs if r["q_lang"] == l]
            got = {"correct": sum(1 for r in rl if r["correct"]),
                   "dev_correct": sum(1 for r in rl if r["correct"] and r["entity"] in dev),
                   "test_correct": sum(1 for r in rl if r["correct"] and r["entity"] not in dev),
                   "test_unsaid": sum(1 for r in rl if (r["fact_id"], l) in uns and r["entity"] not in dev)}
            want = {k: (counts.get(l) or {}).get(k) for k in got}
            checks[f"{s}>{l}"] = got == want
            if l == "en":
                continue
            all_u += int((counts.get(l) or {}).get("unsaid") or 0)
            all_f += sum(1 for r in rl if not r["correct"])
            for r in rl:
                if r["entity"] not in dev:
                    f3w = not r["correct"]
                    items.append((r["entity"], float(f3w), float(f3w and (r["fact_id"], l) in uns)))
    if not items:
        return None
    u, f = defaultdict(list), defaultdict(list)
    for e, fa, un in items:
        f[e].append(fa); u[e].append(un)
    return {"u": {e: float(np.mean(v)) for e, v in u.items()}, "f": {e: float(np.mean(v)) for e, v in f.items()},
            "sources": sources, "n_items_test": len(items), "n_f3_wrong_test": int(sum(x[1] for x in items)),
            "n_unsaid_test": int(sum(x[2] for x in items)),
            "all_entities_point": {"share": all_u / all_f if all_f else None, "n_unsaid": all_u, "n_f3_wrong": all_f,
                                   "note": "every entity (dev + test), item-weighted, from the D2 counts and the LPI "
                                           "rows; no CI"},
            "reconstruction_ok": all(checks.values()) if checks else None,
            "reconstruction_mismatch": sorted(k for k, ok in checks.items() if not ok)}


def h11_pooled(MT: Dict[str, Dict], E: Dict[str, Dict]) -> Optional[Dict]:
    """v4.2 H11: found share among F3 failures, ECLeKTic (parent) minus taught (T1), models with both. Found share =
    Σ unsaid / Σ F3 failures over entity means (as H1); single-world labels on both sides (ECLeKTic facts have one
    world: T1 world-A rows, P1+P2, main languages). Equivalence: TOST p = max(P(d <= -0.1), P(d >= 0.1))."""
    ms = [m for m in MAIN_MODELS if (E.get(m) or {}).get("f")
          and any(d["f"] for d in ((MT.get(m) or {}).get("h1_A") or {}).values())]
    if not ms:
        return None
    tabs, tk = {}, []
    for m in ms:
        tabs[f"{m}|ecl|u"], tabs[f"{m}|ecl|f"] = E[m]["u"], E[m]["f"]
        for l, d in MT[m]["h1_A"].items():
            if d["f"]:
                tabs[f"{m}|t1|{l}|u"], tabs[f"{m}|t1|{l}|f"] = d["u"], d["f"]
                tk.append(f"{m}|t1|{l}")

    def se(d):
        return sum(d[f"{m}|ecl|u"] for m in ms) / sum(d[f"{m}|ecl|f"] for m in ms)

    def st(d):
        return sum(d[k + "|u"] for k in tk) / sum(d[k + "|f"] for k in tk)
    diff = (lambda d: se(d) - st(d))
    res = fboot(tabs, {"diff": diff, "d_lo": diff, "d_hi": diff, "eclektic": se, "taught_T1": st}, "union",
                {"d_lo": -H11_BAND, "d_hi": H11_BAND})
    r = dict(res["diff"])
    r["p_tost"] = max(res["d_lo"]["p_greater"], res["d_hi"]["p_less"])
    return {"res": r, "eclektic": brief(res["eclektic"]), "taught_T1": brief(res["taught_T1"]), "models": ms,
            "taught_cells": tk}


def part_d7(R: Dict[str, Tuple[str, object]]) -> Tuple[Optional[Dict], Dict[str, Dict]]:
    D = d_results(R, "D7")
    E: Dict[str, Dict] = {}
    if not D:
        return None, E
    src = _ecl_sources()
    out = {"definition": "v5 §4 D7: ECLeKTic on the parent (facts known in one language): M1 conversion summary, "
                         "LPI per question language (metrics.lpi), D2 transplant from the SOURCE-language question "
                         "(single-world labels: found = the EN answer ranked first among the 8 EN answers), per "
                         "source language; found_share = H11's ECLeKTic side (ecl_tables)", "models": {}}
    for m in sorted(D):
        vm, v = D[m].get("", (None, {}))
        e: Dict[str, object] = {"vm": vm, "status": v.get("status")}
        e["lpi"] = {l: brief(x, "p_two") for l, x in (v.get("lpi") or {}).items() if isinstance(x, dict)}
        e["m1"] = v.get("m1")
        e["d2"] = {}
        for s_, x in sorted((v.get("d2") or {}).items()):
            if not isinstance(x, dict):
                continue
            t = (x.get("tests") or {}).get("transplant") or {}
            e["d2"][s_] = {"status": x.get("status") or t.get("status"), "counts": x.get("counts"),
                           "skipped": x.get("skipped"), "transplant": _d2_test(t) if t else None}
        tb = ecl_tables(m, v, src)
        if tb:
            E[m] = tb
            r = fboot({"u": tb["u"], "f": tb["f"]}, {"s": lambda d: d["u"] / d["f"]}, "union")["s"]
            e["found_share"] = dict(brief(r), **{k: tb[k] for k in ("sources", "n_items_test", "n_f3_wrong_test",
                                                                    "n_unsaid_test", "all_entities_point",
                                                                    "reconstruction_ok", "reconstruction_mismatch")})
        out["models"][m] = e
    return out, E


# ---- D3
def part_d3(R: Dict[str, Tuple[str, object]]) -> Optional[Dict]:
    D = d_results(R, "D3")
    if not D:
        return None
    out = {"definition": "v5 §4 D3 (geometry.run_D3, base models, FLORES dev + word items): per block the meaning vs "
                         "language silhouette; crossover = first block where meaning clusters beat language "
                         "(meaning_over) and the block where language takes over again (language_back); bridge = "
                         "the Part G bridge recomputed on these sentences. Descriptive (no test)", "models": {}}
    for m in sorted(D):
        vm, v = D[m].get("", (None, {}))
        f = v.get("flores") or {}
        sil = f.get("silhouette") or {}
        out["models"][m] = {"vm": vm, "mid": v.get("mid"), "nb": f.get("nb"), "langs": f.get("langs"),
                            "layers": f.get("layers"), "bridge": f.get("bridge"), "partg_peak": f.get("partg_peak"),
                            "partg_agrees": f.get("partg_agrees"),
                            "crossover": {k: x.get("crossover") for k, x in sil.items()
                                          if isinstance(x, dict) and x.get("crossover") is not None},
                            "words": (v.get("words") or {}).get("values"), "notes": v.get("notes")}
    return out


# ---- D8 (H10)
def h10_pooled() -> Optional[Dict]:
    """v4.2 H10: T1 relative gap (EN − non-EN) ÷ EN, Qwen-1.5B minus Qwen-14B; F3 paired accuracy, P1, non-EN = mean
    over the main languages both have; entity draws shared (the same P1 entities). The 7B main models' gaps on the
    same languages are given beside it."""
    def tabs_of(m):
        t = {l: TABLES.get(((m, "T1", "P1"), "F3", l, "paired", "correct")) for l in ["en"] + MAIN}
        return {l: x for l, x in t.items() if x}
    a, b = tabs_of("q15"), tabs_of("q14")
    ls = [l for l in MAIN if l in a and l in b]
    if "en" not in a or "en" not in b or not ls:
        return None
    ctx = [m for m in MAIN_MODELS if all(l in tabs_of(m) for l in ["en"] + ls)]
    T = {f"{m}|{l}": tabs_of(m)[l] for m in ["q15", "q14"] + ctx for l in ["en"] + ls}

    def gap(d, m):
        return (d[f"{m}|en"] - sum(d[f"{m}|{l}"] for l in ls) / len(ls)) / d[f"{m}|en"]
    stats = {"h10": lambda d: gap(d, "q15") - gap(d, "q14")}
    stats.update({f"gap:{m}": (lambda d, m=m: gap(d, m)) for m in ["q15", "q14"] + ctx})
    stats.update({f"en:{m}": (lambda d, m=m: d[f"{m}|en"]) for m in ["q15", "q14"]})
    res = fboot(T, stats, "union")
    return {"res": res["h10"], "per_model": {k: brief(v) for k, v in res.items() if k != "h10"}, "langs": ls}


def part_d(R: Dict[str, Tuple[str, object]], MT: Dict[str, Dict], cells: Dict[str, Dict],
           log: Callable[[str], None] = print) -> Dict:
    """Every Part D block (each None when its VM outputs are absent) and the pooled pieces of H7, H10, H11, H15."""
    log("Part D ...")
    d7, E = part_d7(R)
    return {"d2": part_d2(R), "d3": part_d3(R), "d4": part_d4(R), "d5": part_d5(R), "d6": part_d6(cells),
            "d7": d7, "m7_deactivation": part_m7abl(R), "h7": h7_pooled(R), "h10": h10_pooled(),
            "h11": h11_pooled(MT, E), "h15": h15_pooled(R)}


# ------------------------------------------------------------------ hypotheses assembly
CLAIMS = {
    "H1": ("Found but not said: the fact is found, and the last step fails",
           "Share of T1's F3 failures classified 'found' (M2)"),
    "H2": ("Learned the word, not the thing", "Fact-specific pull: ΔLPI(taught) − ΔLPI(native), T1 vs parent, on items "
                                              "whose labels differ"),
    "H3": ("Spelling decides transfer", "Transfer-model odds ratio for same string / token Jaccard"),
    "H4": ("Fine-tuning stores new facts near the output", "M8: smallest k (fraction of depth) keeping 90% of EN "
                                                           "accuracy, for T1"),
    "H5": ("English is the inner language, so transfer runs one way",
           "Teacher-normalised: (T3: EN ÷ RU) − (T1: RU ÷ EN)"),
    "H6": ("Script matters beyond language", "T5: ur share of hi (teacher-normalised). Also T4: zh-Hant share of zh"),
    "H7": ("Multilingual distillation moves the fact into the shared space",
           "Concept alignment at the bridge-peak layer (M4), T7 − T1"),
    "H8": ("Fine-tuning edits English-output neurons", "T1 ΔW share on EN-specific LAPE neurons ÷ random-set share"),
    "H9": ("Training format matters", "T14 − T1, non-EN F3 (Qwen)"),
    "H10": ("Size narrows the gap", "T1 relative gap (EN − non-EN) ÷ EN, 1.5B minus 14B"),
    "H11": ("Facts known naturally in one language look like taught facts",
            "Found share among failures, ECLeKTic minus taught (T1)"),
    "H12": ("The inner language follows the pretraining mix",
            "G3: middle-third ZH probability, Qwen − Llama, tasks without EN or ZH"),
    "H13": ("You can't say what you can't translate", "Transfer-model odds ratio for base translatability (G5c)"),
    "H14": ("The model's language map mirrors the family tree",
            "Mantel r: model distance at the bridge peak vs lang2vec genetic distance, per main model"),
    "H15": ("A language direction switches a found fact into the right language",
            "M9 rescue rate of Say failures, minus the random-direction control"),
    "H16": ("Fragmentation hurts transfer", "Transfer-model odds ratio for target token count"),
    "H17": ("Bridge width predicts transfer", "Spearman ρ over (language × model) points: bridge width vs T1 "
                                              "teacher-normalised ℓ accuracy"),
    "H18": ("The English shortcut overtakes the concept during training",
            "M10: maximum non-EN effect share minus final, for T1"),
    "H19": ("A new name has no multilingual home", "Anchoring difference-in-differences (T12)"),
    "H20": ("Two barriers, reading and saying", "Reading gap = teacher-normalised EN − ℓ on year items. Saying gap = "
                                                "the extra gap on word answers. Both for T1"),
    "H21": ("Recognition survives where recall fails", "Recognition-minus-recall index (§4), T1"),
}
PENDING_NEEDS = {
    "H5": "T3 (FT-RU) states from Part D1 (<m>_bat_T3_P1A / P1B) and the teacher rows",
    "H7": "Part D4 M4 concept rows for T7 and T1 (<m>_d4_T7_m4_concept, <m>_d4_T1_m4_concept) and <m>:D4:* summaries",
    "H10": "Qwen-1.5B and Qwen-14B T1 states (Part D8: q15_bat_T1_P1A / P1B, q14_bat_T1_P1A / P1B)",
    "H11": "Part D7 (<m>:D7, <m>_ecl_lpi, <m>_d2_ecl_<source>) and the T1 F3 / F4 rows",
    "H15": "Part D5 M9 rows (<m>_<m>_T1_m9)",
    "H18": "Part D5 M10 rows (<m>_m10_T1) and <m>:M10:T1",
}


def _r_from_dict(d: Optional[dict], est="est", lo="lo", hi="hi", p=None) -> Optional[dict]:
    if not d:
        return None
    return {"est": d.get(est), "lo": d.get(lo), "hi": d.get(hi), "p": d.get(p) if p else None,
            "n_entities": d.get("n_entities")}


def d2_h1_brief(d2: Optional[Dict]) -> Optional[Dict]:
    """Part D2's behavioural H1 per model and arm (pooled non-EN unsaid share among F3 failures, as run)."""
    if not d2:
        return None
    return {m: {a: (e.get("h1") or {}).get("pooled") for a, e in arms.items() if e.get("h1")}
            for m, arms in d2["models"].items()}


def _no_part(PD: Dict, block: str, h: str) -> Dict:
    """A Part D hypothesis without its pooled result: pending if the Part D block is absent, else not computable."""
    if PD.get(block):
        return _entry(*CLAIMS[h], None, None, "above", 0.0,
                      status=f"not computable: the Part D outputs exist but lack the rows ({PENDING_NEEDS[h]})")
    return pending(*CLAIMS[h], PENDING_NEEDS[h])


def part_d_hypotheses(H: Dict[str, Dict], PD: Dict) -> None:
    """H7, H10, H11, H15 and H18 from the Part D results (part_d); pending when their VM outputs are absent."""
    # H7
    h7 = PD.get("h7")
    H["H7"] = _entry(*CLAIMS["H7"], h7["res"], "p_greater", "above", 0.0, per_model=h7["per_model"],
                     models=h7["models"],
                     definition_note="M4 concept 'hit' (Part D4 m4_concept rows) at the bridge-peak block (Part G), "
                                     "non-EN question languages pooled, T7 (P1-A) - T1 (P1-A), entity-clustered; "
                                     "models pooled as the mean of the per-model differences") \
        if h7 else _no_part(PD, "d4", "H7")
    # H10
    h10 = PD.get("h10")
    H["H10"] = _entry(*CLAIMS["H10"], h10["res"], "p_greater", "above", 0.0, per_model=h10["per_model"],
                      langs=h10["langs"],
                      definition_note="F3 paired accuracy, P1 (q15 / q14 T1 P1-A + P1-B); gap = (EN - mean over the "
                                      "main languages) / EN per model; 1.5B gap - 14B gap on shared entity draws. "
                                      "per_model also gives the 7B main models' gaps on the same languages") \
        if h10 else pending(*CLAIMS["H10"], PENDING_NEEDS["H10"])
    # H11
    h11, d7 = PD.get("h11"), PD.get("d7")
    if h11:
        H["H11"] = _entry(*CLAIMS["H11"], h11["res"], "p_tost", "within", H11_BAND,
                          eclektic=h11["eclektic"], taught_T1=h11["taught_T1"], models=h11["models"],
                          status="computed on the D2 test entities (75%; d2_causal keeps no per-item labels for its "
                                 "dev entities); all-entity point shares in part_d.d7.models.<m>.found_share",
                          definition_note="found share among F3 failures = Σ unsaid / Σ F3 failures over entity "
                                          "means. ECLeKTic: parent, single world, found = the EN answer ranked "
                                          "first among the 8 EN answers, F3 = the target-language answer ranked "
                                          "first (D7's d2 labels), non-EN target languages, source language left out. "
                                          "Taught: T1 (P1 + P2) world-A rows (single world, as ECLeKTic), F4 right "
                                          "and F3 wrong, main languages. p = TOST (max of the two one-sided p "
                                          "against ±0.10); supported = the CI inside ±0.10 and Holm rejects",
                          secondary_taught_paired_labels={k: (H.get("H1") or {}).get(k) for k in ("est", "lo", "hi")})
    elif d7:
        H["H11"] = _entry(*CLAIMS["H11"], None, None, "within", H11_BAND,
                          status="not computable: the ECLeKTic rows could not be matched to D2's labels (see "
                                 "part_d.d7.models.<m>.found_share)")
    else:
        H["H11"] = pending(*CLAIMS["H11"], PENDING_NEEDS["H11"])
    # H15
    h15 = PD.get("h15")
    H["H15"] = _entry(*CLAIMS["H15"], h15["res"], "p_greater", "above", 0.0, per_model=h15["per_model"],
                      models=h15["models"],
                      definition_note="M9 on T1 (world-A state): the say failures are D2's unsaid items (v5 D5); per "
                                      "item rescued (steered F3 right) - rescued_random (a random direction of the "
                                      "same norm), entity-clustered; models pooled as the mean") \
        if h15 else pending(*CLAIMS["H15"], PENDING_NEEDS["H15"])
    # H18: per main model (T1); with both, both must hold (headline = the binding model, the larger p)
    d5 = PD.get("d5") or {}
    per = {m: arms["T1"] for m, arms in (d5.get("models") or {}).items()
           if m in MAIN_MODELS and (arms.get("T1") or {}).get("h18_recomputed")}
    if per:
        bind = max(per, key=lambda m: _fin(per[m]["h18_recomputed"].get("p")) if math.isfinite(
            _fin(per[m]["h18_recomputed"].get("p"))) else 1.0)
        r = per[bind]["h18_recomputed"]
        vs = [per[m]["h18_recomputed"]["verdict_ci"] for m in per]
        v = "supported" if all(x == "supported" for x in vs) else ("refuted" if "refuted" in vs else "unclear")
        corr = {m: per[m].get("h18_from_en_learned") for m in per}
        vc = [(x or {}).get("verdict_ci") for x in corr.values()]
        H["H18"] = {"claim": CLAIMS["H18"][0], "statistic": CLAIMS["H18"][1], "status": "computed",
                    "est": r.get("est"), "lo": r.get("lo"), "hi": r.get("hi"), "p": r.get("p"),
                    "n_entities": r.get("n_entities"), "verdict_ci": v, "binding_model": bind,
                    "direction": f"point >= {H18_MIN:g} points and CI lower bound > 0 (per main model)",
                    "definition_note": "mech.h18_statistic recomputed from the M10 rows (equal to the VM's as run): "
                                       "100 x (max over the 8 checkpoints of the non-EN effect share - the final "
                                       "share); p = P(stat <= 0) from the same draws",
                    "per_model": {m: {"as_run": per[m].get("h18_as_run"), "recomputed": per[m]["h18_recomputed"]}
                                  for m in per},
                    "post_hoc_correction": {
                        "per_model": corr,
                        "verdict_ci": ("supported" if vc and all(x == "supported" for x in vc) else
                                       "refuted" if "refuted" in vc else "unclear"),
                        "reason": "the effect share is a ratio over the EN effect; at the first checkpoints EN F3 is "
                                  "at chance, the EN effect is near 0 and the share explodes (as run the maximum is "
                                  "the first checkpoint). The correction starts at the first checkpoint whose EN F3 "
                                  "paired accuracy CI lies above chance"}}
    else:
        H["H18"] = _no_part(PD, "d5", "H18")


def m2_as_run(R: Dict[str, Tuple[str, object]], m: str) -> Optional[Dict]:
    """The VM's M2 read / find / say shares over all main languages (results[m:M:T1].M2.summary.all), as run."""
    v = R.get(f"{m}:M:T1")
    if not (v and isinstance(v[1], dict) and isinstance(v[1].get("M2"), dict)):
        return None
    a = (v[1]["M2"].get("summary") or v[1]["M2"]).get("all") or {}
    return {"vm": v[0], "key": f"{m}:M:T1",
            "M2_all": {k: a.get(k) for k in ("n_wrong", "share_say", "share_read", "share_find")}}


def build_hypotheses(MT: Dict[str, Dict], tm: Dict, PG: Optional[Dict], PM: Optional[Dict], R: Dict,
                     repairs: dict, PD: Optional[Dict] = None) -> Dict[str, Dict]:
    PD = PD or {}
    H: Dict[str, Dict] = {}
    # H1 behavioural
    h1 = h1_pooled(MT)
    as_run = {m: m2_as_run(R, m) for m in MT if m2_as_run(R, m)}
    if h1:
        H["H1"] = _entry(*CLAIMS["H1"], h1["pooled"]["share"], "p_greater", "above", 0.5,
                         status="behavioural (v5 §4 D2: H1's statistic, post-hoc correction of M2): unsaid share "
                                "= F3 wrong and F4 right, among paired F3 failures, on the full T1 battery; D2's own "
                                "100-fact run and its causal tests are in part_d.d2 and why-chain link 3",
                         definition_note="M2 'found' (as run) is invalid (R3: patching flips 14-21% of correct items); "
                                         "the behavioural share is the computable reading of 'found among failures'",
                         as_run_M2_invalid_R3=as_run, failure_rate=brief(h1["pooled"]["fail"]),
                         per_model_lang=h1["per_model_lang"],
                         secondary_P1_only_as_DX5=brief((h1_pooled(MT, "h1_p1") or {}).get("pooled", {}).get("share")),
                         part_d2_behavioural=d2_h1_brief(PD.get("d2")))
    else:
        H["H1"] = _entry(*CLAIMS["H1"], None, None, "above", 0.5, status="not computable: no T1 F3 / F4 rows")
    # H2
    h2 = h2_pooled(MT)
    as_run2 = {m: {"vm": R[f"{m}:native:H2"][0], "status": "as run: all NaN in the VM summary (native rows were "
                   "not joined); recomputed here from the saved rows"} for m in MT if f"{m}:native:H2" in R}
    if h2 and h2.get("pull"):
        H["H2"] = _entry(*CLAIMS["H2"], h2["pull"], "p_less", "below", 0.0,
                         definition_note="taught: T1 P1 (states P1A and P1B) F3 rows in the main languages, entity "
                                         "clusters; native: the T1 states' native rows (P1B relabelled world B) vs the "
                                         "parent's (duplicated as worlds A and B), item clusters; two-sample bootstrap; "
                                         "pooled: per-entity / per-item mean over the two models",
                         dlpi_taught=brief(h2["dlpi_taught"]), dlpi_native=brief(h2["dlpi_native"]),
                         n_taught_entities=h2["pull"].get("n_x"), n_native_items=h2["pull"].get("n_y"),
                         per_model=h2["per_model"], as_run=as_run2)
    else:
        H["H2"] = _entry(*CLAIMS["H2"], None, None, "below", 0.0,
                         status=(h2 or {}).get("status", "not computable: no T1 / parent / native rows"))
    # H3, H13, H16 from the pooled transfer model (main languages)
    fit = (tm.get("pooled") or {}).get("main") or {}
    ors = fit.get("odds_ratios") or {}
    if ors:
        ss, jc = ors.get("same_string"), ors.get("jaccard")
        parts = [x for x in (ss, jc) if x]
        if parts:
            bind = max(parts, key=lambda x: x["p_greater"])       # the weaker odds ratio decides an IUT
            lo, hi = bind["lo"], bind["hi"]
            v = ("supported" if all(x["lo"] > 1 for x in parts) else
                 ("refuted" if all(x["hi"] <= 1 for x in parts) else "unclear"))
            H["H3"] = {"claim": CLAIMS["H3"][0], "statistic": CLAIMS["H3"][1], "status": "computed",
                       "est": {"same_string": ss and ss["or"], "jaccard": jc and jc["or"]}, "lo": lo, "hi": hi,
                       "p": max(x["p_greater"] for x in parts), "verdict_ci": v, "direction": "above 1",
                       "definition_note": "both spelling odds ratios (same string, token Jaccard) from the pooled "
                                          "main-language transfer model; supported if both CIs are above 1 (p = the "
                                          "larger one-sided p, an intersection-union test), refuted if neither CI "
                                          "reaches above 1; lo / hi = the CI of the binding (larger-p) odds ratio",
                       "same_string": ss, "jaccard": jc, "spelling_block_lr": fit.get("spelling_block_lr")}
        for h, c, d in (("H13", "translatable", "above"), ("H16", "n_tok", "below")):
            x = ors.get(c)
            if x:
                H[h] = {"claim": CLAIMS[h][0], "statistic": CLAIMS[h][1], "status": "computed", "est": x["or"],
                        "lo": x["lo"], "hi": x["hi"], "p": x["p_greater"] if d == "above" else x["p_less"],
                        "verdict_ci": verdict_ci(x["lo"], x["hi"], d, 1.0), "direction": f"{d} 1",
                        "definition_note": "pooled main-language transfer model (both models, model indicator), "
                                           "OR per 1 SD (v4.2 §9 pooling rule); per_model = the per-model fits",
                        "per_model": {m: ((tm["per_model"][m].get("main") or {}).get("odds_ratios") or {}).get(c)
                                      for m in tm.get("per_model", {})}}
                H[h]["per_model_verdict_ci"] = {m: verdict_ci(o["lo"], o["hi"], d, 1.0)
                                                for m, o in H[h]["per_model"].items() if o}
    for h in ("H3", "H13", "H16"):
        H.setdefault(h, _entry(*CLAIMS[h], None, None, "above", 1.0,
                               status=f"not computable: transfer model: {fit.get('status', 'no units')}"))
    # H4 (Qwen; Llama after Part D)
    if PM:
        per = {}
        for m, e in PM.items():
            h4 = e.get("h4") or {}
            rec = h4.get("recomputed")
            if rec and m in MAIN_MODELS:
                per[m] = {"est": rec.get("est"), "lo": rec.get("lo"), "hi": rec.get("hi"),
                          "p": h4.get("p_greater_033"), "n_entities": rec.get("n_entities"), "as_run": h4.get("as_run"),
                          "file": h4.get("file"), "vm": h4.get("vm")}
        if per:
            ms = sorted(per)
            r = per[max(ms, key=lambda m: per[m]["p"] if per[m]["p"] is not None else 1.0)]   # binding model
            if all(per[m]["est"] is not None and per[m]["est"] >= 0.5 and (per[m]["lo"] or 0) > 0.33 for m in ms):
                v = "supported"
            elif all(per[m]["hi"] is not None and per[m]["hi"] < 0.33 for m in ms):
                v = "refuted"
            else:
                v = "unclear"
            H["H4"] = {"claim": CLAIMS["H4"][0], "statistic": CLAIMS["H4"][1], "est": r["est"], "lo": r["lo"],
                       "hi": r["hi"], "p": r["p"], "verdict_ci": v, "direction": "point >= 0.5 and lo > 0.33",
                       "status": "computed for " + ", ".join(ms) + ("" if set(ms) >= set(MAIN_MODELS) else
                                                                     "; Llama M8 pending Part D4"),
                       "definition_note": "mech.h4_statistic (the deepest cut keeping >= 90% of EN accuracy, upper "
                                          "side); refuted if the CI lies below 0.33; p = one-sided vs 0.33 from the "
                                          "same draws; with both main models, both must hold (the headline is the "
                                          "binding model: the larger p)", "per_model": per}
    H.setdefault("H4", _entry(*CLAIMS["H4"], None, None, "above", 0.33, status="not computable: no M8 rows"))
    # H5 (Part D)
    h5 = h5_pooled(MT)
    if h5:
        sec = {}
        for tag, l, arm in (("h5_t4", "zh", "T4"), ("h5_t5", "hi", "T5")):
            x = h5_pooled(MT, tag, l)
            sec[f"{l}_{arm}"] = ({k: brief(v, "p_greater") for k, v in x["res"].items()} if x else
                                 f"not computable: no {arm} (FT-{l.upper()}) and T1 {l.upper()} / teacher rows")
        H["H5"] = _entry(*CLAIMS["H5"], h5["res"]["asym"], "p_greater", "above", 0.0,
                         definition_note="F3 P1 paired, tn = cc(arm) / cc(teacher) per language; per model "
                                         "tn_T3(en) / tn_T3(ru) - tn_T1(ru) / tn_T1(en), mean over the models with T3; "
                                         "secondary ZH / HI: FT-ZH (T4) / FT-HI (T5) in place of T3",
                         per_model={k: brief(v) for k, v in h5["res"].items() if k != "asym"}, models=h5["models"],
                         secondary=sec)
    else:
        H["H5"] = pending(*CLAIMS["H5"], PENDING_NEEDS["H5"])
    # H6
    h6, h6b = ratio_pooled(MT, "h6", "ur", "hi", 0.8), ratio_pooled(MT, "h6_t4", "zh-Hant", "zh", 0.8)
    if h6:
        r = h6["res"]["share"]
        v = "supported" if r["hi"] < 0.8 else ("refuted" if r["lo"] > 0.9 else "unclear")
        H["H6"] = {"claim": CLAIMS["H6"][0], "statistic": CLAIMS["H6"][1], "status": "computed", "est": r["est"],
                   "lo": r["lo"], "hi": r["hi"], "p": r["p_less"], "n_entities": r["n_entities"], "verdict_ci": v,
                   "direction": "upper bound < 0.8 (refuted if lower bound > 0.9)",
                   "definition_note": "T5 F3 P1 paired; share = (mean over models of tn(ur)) / (mean over models of "
                                      "tn(hi)); tn = cc(T5) / cc(teacher), same language; p = P(share >= 0.8)",
                   "per_model": {k: brief(v) for k, v in h6["res"].items() if k != "share"},
                   "secondary_T4_zhHant_share_of_zh": ({k: brief(v) for k, v in h6b["res"].items()} if h6b else None)}
    else:
        H["H6"] = _entry(*CLAIMS["H6"], None, None, "below", 0.8, status="not computable: no T5 rows")
    part_d_hypotheses(H, PD)
    # H8
    if PM:
        per = {m: e["h8"] for m, e in PM.items() if (e.get("h8") or {}).get("recomputed") and m in MAIN_MODELS}
        if per:
            ms = sorted(per)
            bind = max(ms, key=lambda m: per[m]["p_greater_1"])     # both models must hold: the larger p binds
            r, p = per[bind]["recomputed"], per[bind]["p_greater_1"]
            H["H8"] = {"claim": CLAIMS["H8"][0], "statistic": CLAIMS["H8"][1], "est": r["ratio"], "lo": r["lo"],
                       "hi": r["hi"], "p": p, "verdict_ci": verdict_ci(r["lo"], r["hi"], "above", 1.0),
                       "direction": "above 1",
                       "status": "computed for " + ", ".join(ms) + ("" if set(ms) >= set(MAIN_MODELS) else
                                                                     "; Llama M6 map pending Part D4"),
                       "definition_note": "mech.h8_statistic: share of T1's neuron change on EN LAPE neurons ÷ the "
                                          "exact layer-matched random share; CI by resampling the EN neurons within "
                                          "layers; p = one-sided vs 1 from the same draws; with both main models "
                                          "the headline is the binding model (the larger p)",
                       "per_model": {m: {"recomputed": per[m]["recomputed"], "as_run": per[m].get("as_run"),
                                         "p": per[m]["p_greater_1"]} for m in ms}}
    H.setdefault("H8", _entry(*CLAIMS["H8"], None, None, "above", 1.0, status="not computable: no M6 map / LAPE sets"))
    # H9
    t14 = {l: TABLES.get((("q7", "T14", "P1"), "F3", l, "paired", "correct")) for l in MAIN}
    t1 = {l: TABLES.get((("q7", "T1", "P1"), "F3", l, "paired", "correct")) for l in MAIN}
    ls = [l for l in MAIN if t14[l] and t1[l]]
    if ls:
        tabs = {**{f"T14|{l}": t14[l] for l in ls}, **{f"T1|{l}": t1[l] for l in ls}}
        res = fboot(tabs, {"d": lambda d: sum(d[f"T14|{l}"] - d[f"T1|{l}"] for l in ls) / len(ls)}, "union")["d"]
        H["H9"] = _entry(*CLAIMS["H9"], res, "p_two", "nonzero", 0.0,
                         definition_note="Qwen P1, paired F3 accuracy, mean over the main languages of T14 − T1 "
                                         "(T13 did not run); two-sided p",
                         by_lang=diff_tables({l: (t14[l], t1[l]) for l in ls}))
        allt = [l for l in TEST if TABLES.get((("q7", "T14", "P1"), "F3", l, "paired", "correct"))
                and TABLES.get((("q7", "T1", "P1"), "F3", l, "paired", "correct"))]
        if allt:
            tabs = {**{f"T14|{l}": TABLES[(("q7", "T14", "P1"), "F3", l, "paired", "correct")] for l in allt},
                    **{f"T1|{l}": TABLES[(("q7", "T1", "P1"), "F3", l, "paired", "correct")] for l in allt}}
            H["H9"]["secondary_all_test_languages"] = brief(
                fboot(tabs, {"d": lambda d: sum(d[f"T14|{l}"] - d[f"T1|{l}"] for l in allt) / len(allt)},
                      "union")["d"], "p_two")
    else:
        H["H9"] = _entry(*CLAIMS["H9"], None, None, "nonzero", 0.0, status="not computable: no T14 rows")
    # H12, H14, H17 (Part G)
    if PG and PG.get("h12") and "diff" in PG["h12"]:
        g = PG["h12"]
        H["H12"] = {"claim": CLAIMS["H12"][0], "statistic": CLAIMS["H12"][1], "status": "final (Part G)",
                    "est": g["diff"], "lo": g["ci"][0], "hi": g["ci"][1], "p": g.get("p_greater"),
                    "verdict_ci": verdict_ci(g["ci"][0], g["ci"][1], "above", 0.0), "direction": "above 0",
                    "qwen": g.get("qwen"), "llama": g.get("llama"), "tasks": g.get("tasks"),
                    "definition_note": "geometry.h12 on the merged Part G summaries; p from its replicated draws"}
    else:
        H["H12"] = _entry(*CLAIMS["H12"], None, None, "above", 0.0, status="not computable: Part G not run here")
    if PG and isinstance(PG.get("h14"), dict) and PG["h14"].get("models"):
        mods = PG["h14"]["models"]
        rs = {m: v.get("r") for m, v in mods.items()}
        ps = {m: v.get("p") for m, v in mods.items()}
        if all(r is not None and r > 0 and p is not None and p < 0.05 for r, p in zip(rs.values(), ps.values())) \
                and set(mods) >= set(MAIN_MODELS):
            v = "supported"
        elif all(r is not None and r <= 0 for r in rs.values()):
            v = "refuted"
        else:
            v = "unclear"
        H["H14"] = {"claim": CLAIMS["H14"][0], "statistic": CLAIMS["H14"][1], "status": "computed",
                    "est": rs, "lo": None, "hi": None, "p": max(p for p in ps.values() if p is not None),
                    "verdict_ci": v, "direction": "r > 0 and p < 0.05 after Holm, per main model",
                    "definition_note": "Mantel (geometry.posthoc_model, CKA distance of mean states, 10,000 "
                                       "permutations) at the bridge-peak layer; a permutation test has no CI. The "
                                       "family-wise p entering Holm is the larger of the two models' one-sided p "
                                       "(both must hold, intersection-union); h14_within_models = geometry.h14 (Holm "
                                       "over the two models only)",
                    "per_model": mods, "h14_within_models": PG["h14"], "partial_mantel": PG.get("h14_partial"),
                    "family_survives_script": {m: (PG.get("h14_partial", {}).get(m, {}).get("cka_mean") or {})
                                               .get("family_survives_script") for m in mods}}
    else:
        H["H14"] = _entry(*CLAIMS["H14"], None, None, "above", 0.0, status="not computable: Part G not run here")
    if PG and PG.get("h17_main") and "rho" in PG["h17_main"]:
        g = PG["h17_main"]
        H["H17"] = {"claim": CLAIMS["H17"][0], "statistic": CLAIMS["H17"][1], "status": "computed", "est": g["rho"],
                    "lo": g["ci"][0], "hi": g["ci"][1], "p": g.get("p_greater"),
                    "verdict_ci": verdict_ci(g["ci"][0], g["ci"][1], "above", 0.0), "direction": "above 0",
                    "definition_note": "geometry.h17: Spearman ρ over (main language × model) points of the G1 bridge "
                                       "width vs T1 (P1+P2) teacher-normalised F3 accuracy; bootstrap over languages",
                    "points": g.get("points"), "secondary_all_test_languages": PG.get("h17_test")}
    else:
        H["H17"] = _entry(*CLAIMS["H17"], None, None, "above", 0.0, status="not computable: Part G not run here")
    # H19
    h19 = h19_pooled(MT)
    if h19:
        H["H19"] = _entry(*CLAIMS["H19"], h19["res"]["did"], "p_greater", "above", 0.0,
                          definition_note="[anchored − unanchored] in A-ML (T12a) minus [anchored − unanchored] in A-EN "
                                          "(T12b), F3 paired, P1; mean over the main languages and the two models; "
                                          "anchors: data_study/anchors.json (seed 310102); entities resampled jointly "
                                          "(union)",
                          components={k: brief(v) for k, v in h19["res"].items() if k != "did"},
                          r6=(f"{POST_HOC} (R6): Qwen T12b is paired here from the saved rows; the VM summary of the "
                              "P1B state was written unpaired ('world A rows missing'), so the as-run number does "
                              "not exist"))
    else:
        H["H19"] = _entry(*CLAIMS["H19"], None, None, "above", 0.0, status="not computable: no T12a / T12b rows")
    # H20
    h20 = h20_pooled(MT)
    if h20:
        rg, sg = h20["res"]["reading_gap"], h20["res"]["saying_gap"]
        both = [verdict_ci(x["lo"], x["hi"], "above", 0.0) for x in (rg, sg)]
        v = "supported" if all(b == "supported" for b in both) else ("refuted" if "refuted" in both else "unclear")
        es = h20.get("effect_share") or {}
        H["H20"] = {"claim": CLAIMS["H20"][0], "statistic": CLAIMS["H20"][1], "status": "computed",
                    "est": {"reading_gap": rg["est"], "saying_gap": sg["est"]},
                    "lo": {"reading_gap": rg["lo"], "saying_gap": sg["lo"]},
                    "hi": {"reading_gap": rg["hi"], "saying_gap": sg["hi"]},
                    "p": max(rg["p_greater"], sg["p_greater"]), "verdict_ci": v, "direction": "both above 0",
                    "definition_note": "metrics.two_barrier pooled: tn per (model, language, answer class: year vs "
                                       "word), T1 P1+P2 F3 with the teacher P1+P2; mean over the main languages and "
                                       "models; p = the larger one-sided p (both must hold); refuted if either CI "
                                       "lies at or below 0",
                    "reading_gap": brief(rg, "p_greater"), "saying_gap": brief(sg, "p_greater"),
                    "word_gap": brief(h20["res"]["word_gap"]),
                    "per_model_lang": {k: {s: brief(x) for s, x in v_.items()} for k, v_ in h20["per_model_lang"].items()},
                    "effect_share_version": {k: brief(x, "p_greater") for k, x in es.items()}}
    else:
        H["H20"] = _entry(*CLAIMS["H20"], None, None, "above", 0.0, status="not computable: no T1 / teacher rows")
    # H21
    h21 = h21_pooled(MT)
    st21 = (repairs.get("R2") or {}).get("h21") or "provisional: H21 limited to F7 vs F1"
    if h21:
        H["H21"] = _entry(*CLAIMS["H21"], h21["res"]["rmr"], "p_greater", "above", 0.0,
                          status=st21 + ("; R2: the shown formats (F5-F7) had no teacher rows, so their calibration "
                                         "was unchecked (teacher shown rows that exist now, e.g. Part D's "
                                         "<m>_bat_teacher_P1_shown, appear under cells.<m>.teacher.P1)"),
                          definition_note="(F7 share of EN) − (F1 share of EN), share of EN = cc(ℓ) / cc(EN), T1 P1 "
                                          "(F7 from the Full battery, F1 from the Core battery), paired; mean over the "
                                          "main languages and the two models; F9 not used (R1: unreliable)",
                          recognition_share=brief(h21["res"]["recognition_share"]),
                          recall_share=brief(h21["res"]["recall_share"]), per_model_lang=h21["per_model_lang"])
    else:
        H["H21"] = _entry(*CLAIMS["H21"], None, None, "above", 0.0, status="not computable: no T1 F7 / F1 rows")
    # Holm over the 21 primary tests
    order = [f"H{i}" for i in range(1, 22)]
    pv = {}
    for h in order:
        p = H[h].get("p")
        pv[h] = float(p) if isinstance(p, (int, float)) and math.isfinite(p) else None
    hz = M.holm(pv)
    for h in order:
        H[h]["p_holm"] = hz[h]["p_adj"]
        H[h]["holm_reject"] = bool(hz[h]["reject"]) if pv[h] is not None else None
        if H[h].get("verdict") == "pending":
            continue
        H[h]["verdict"] = final_verdict(H[h]["verdict_ci"], H[h]["holm_reject"])
    return {h: H[h] for h in order}


def _per_model_rule(per: Dict[str, Optional[dict]], direction: str) -> str:
    """A why-chain link read per main model: supported if the CI rule holds in every model with data, refuted if it
    fails the other way in any, unclear otherwise (as H4 / H18)."""
    vs = [verdict_ci(r.get("lo"), r.get("hi"), direction) for r in per.values() if r]
    if not vs:
        return "pending"
    return "supported" if all(v == "supported" for v in vs) else ("refuted" if "refuted" in vs else "unclear")


def _d4_link(PD: Dict, pair: str, direction: str, rule: str, statistic: str) -> Optional[Dict]:
    """A why-chain 'current' from the D4 comparison `pair` (diff at the bridge peak) per main model."""
    mods = ((PD.get("d4") or {}).get("models") or {})
    per = {m: ((mods.get(m) or {}).get("compare") or {}).get(pair, {}).get("diff_at_bridge") for m in MAIN_MODELS}
    per = {m: r for m, r in per.items() if r}
    if not per:
        return None
    return {"statistic": statistic, "per_model": per, "verdict": _per_model_rule(per, direction), "rule": rule,
            "status": "computed"}


def why_chain(H: Dict[str, Dict], MT: Dict[str, Dict], svm: Dict[str, Dict], R: Dict, PM: Optional[Dict],
              PD: Optional[Dict] = None) -> List[Dict]:
    PD = PD or {}
    def hb(h):
        e = H[h]
        return {"hypothesis": h, "est": e.get("est"), "lo": e.get("lo"), "hi": e.get("hi"), "p_holm": e.get("p_holm"),
                "verdict": e.get("verdict"), "status": e.get("status")}
    # link 1 extras: T9 bands (top / middle / bottom third LoRA), EN and RU, Qwen P1 F3
    t9 = {}
    for l in ("en", "ru"):
        tb = {a: TABLES.get((("q7", a, "P1"), "F3", l, "paired", "correct")) for a in ("T1", "T9a", "T9b", "T9c")}
        if all(tb.values()):
            r = fboot({a: t for a, t in tb.items()}, {**{a: (lambda d, a=a: d[a]) for a in tb},
                                                      "T9c - T9a": lambda d: d["T9c"] - d["T9a"],
                                                      "T9c - T1": lambda d: d["T9c"] - d["T1"]})
            t9[l] = {k: brief(v, "p_two") for k, v in r.items()}
    dw = {m: dw_by_depth(R, m) for m in MAIN_MODELS}
    # link 3: F2 / F4 vs F3 (T1 P1, main languages pooled)
    l3_f = {}
    for m, T in MT.items():
        t = T.get("link3") or {}
        ls = [l for l in MAIN if all(t.get(f"{f}|{l}") for f in ("F2", "F3", "F4"))]
        if ls:
            tabs = {f"{f}|{l}": t[f"{f}|{l}"] for f in ("F2", "F3", "F4") for l in ls}
            mean = (lambda f: (lambda d: sum(d[f"{f}|{l}"] for l in ls) / len(ls)))
            r = fboot(tabs, {"F2": mean("F2"), "F3": mean("F3"), "F4": mean("F4"),
                             "F4 - F3": lambda d: mean("F4")(d) - mean("F3")(d),
                             "F2 - F3": lambda d: mean("F2")(d) - mean("F3")(d)}, "union")
            l3_f[m] = {k: brief(v, "p_greater") for k, v in r.items()}
    # link 5: T7 - T1 (F3) at HI, UR, AS and the main languages pooled; Part D6 arms (T7HI, T10-all) when present
    l5_f, d6_arms = {}, ("T7", "T10-all")
    for m, s in svm.items():
        if not s:
            continue
        f3 = s["formats"].get("F3", {})
        for l in ("hi", "ur", "as", "main"):
            for vk in ("paired", "acc_A"):
                for k, v in (f3.get(l, {}).get(vk, {}).get("methods") or {}).items():
                    if k.startswith(d6_arms):
                        l5_f.setdefault(m, {}).setdefault(l, {})[f"{k} ({'paired' if vk == 'paired' else 'world A'})"] = v
                for k, v in (f3.get(l, {}).get(vk, {}).get("seed") or {}).items():
                    if k.startswith("T7"):
                        l5_f.setdefault(m, {}).setdefault(l, {})[f"{k} ({'world A'}, seed noise)"] = v

    # Part D pieces per main model
    d2m = (PD.get("d2") or {}).get("models") or {}
    d5m = (PD.get("d5") or {}).get("models") or {}
    m7 = (PD.get("m7_deactivation") or {}).get("models") or {}
    d3m = (PD.get("d3") or {}).get("models") or {}
    m8_t7 = {}
    for m in MAIN_MODELS:
        v = R.get(f"{m}:M:T7")
        h4 = (((v[1] if v else {}) or {}).get("M8") or {}).get("h4") if v else None
        if isinstance(h4, dict):
            m8_t7[m] = dict(brief(h4, "p_greater") or {}, vm=v[0], supported_as_run=h4.get("supported"))
    transplant = {m: {a: {t: {k: x.get(k) for k in ("status", "chosen", "net_rescue", "flip", "rescue_to_en")}
                          for t, x in (d2m[m][a].get("causal") or {}).items()}
                      for a in ("T1", "T7", "parent", "teacher") if a in d2m[m]}
                  for m in MAIN_MODELS if m in d2m}
    l3 = _d4_link(PD, "T1 - parent", "below",
                  "supported if T1 - parent (diff = s_fact - s_lang at the bridge peak) has its CI below 0 in every "
                  "main model with data (T1 items group less by fact than native facts) and H1 (behavioural found "
                  "share) is supported; refuted if the CI lies above 0 in any model or H1 is refuted",
                  "D4: T1 - parent, fact clustering (diff) at the bridge peak")
    if l3:
        h1v = (H.get("H1") or {}).get("verdict")
        v = l3["verdict"]
        l3["verdict"] = ("supported" if v == "supported" and h1v == "supported" else
                         "refuted" if "refuted" in (v, h1v) else "unclear")
        l3["d4_verdict"], l3["H1_verdict"] = v, h1v
    l5 = _d4_link(PD, "T7 - T1", "above",
                  "supported if T7 - T1 (fact clustering at the bridge peak) has its CI above 0 in every main model "
                  "with data; refuted if below 0 in any. The 'where it stops' half is read from D6 by language "
                  "(seen vs held out) and the T7 - T1 F3 gaps; descriptive",
                  "D4: T7 - T1, fact clustering (diff) at the bridge peak")
    d6m = (PD.get("d6") or {}).get("models") or {}
    d6 = {m: {a: x.get("seen_vs_held_out") for a, x in arms.items()} for m, arms in d6m.items()}
    h18c = (H.get("H18") or {}).get("post_hoc_correction")

    def link(name, claim, decisive, primary, evidence, pending_parts):
        v = primary["verdict"] if primary and primary.get("verdict") not in (None, "pending") else "pending"
        return {"link": name, "claim": claim, "decisive_test": decisive, "current": primary, "verdict": v,
                "evidence": evidence, "pending": pending_parts or None}

    def missing(*need):
        return ", ".join(n for n, ok in need if not ok)
    return [
        link("1. Where", "Plain FT writes the new fact mostly in the upper layers", "M8 depth (T1); T9 bands; ΔW per "
             "depth", hb("H4"), {"T9_bands_qwen_F3_P1": t9, "dW_per_depth": dw, "M8_T7_as_run": m8_t7},
             missing(("Llama M8 (T1)", "l8" in ((H.get("H4") or {}).get("per_model") or {})))),
        link("2. What form", "As the English output word", "ΔLPI taught vs native; delta logit lens; EN-neuron "
             "overlap; conversion curves", hb("H2"),
             {"H8_EN_neuron_overlap": hb("H8"),
              "M7_deactivation": {m: {a: x.get("effect_minus_random") for a, x in arms.items()}
                                  for m, arms in m7.items()},
              "D5_lpi_by_step": {m: (arms.get("T1") or {}).get("lpi_by_step") for m, arms in d5m.items()}},
             missing(("M7 deactivation (D4)", bool(m7)), ("D5 conversion curves", bool(d5m)))),
        link("3. Meaning reached?", "ℓ questions reach the fact, but the fact does not sit in the shared meaning "
             "space", "F2 / F4 high; D2 unsaid share and transplant rescue; D4 fact clustering",
             l3 or {"verdict": "pending", "status": "D4 is the decisive test"},
             {"F2_F4_vs_F3_T1_P1_main": l3_f, "H1_behavioural_unsaid_share": hb("H1"),
              "D2_behavioural_unsaid_share": d2_h1_brief(PD.get("d2")), "D2_causal_tests": transplant,
              "D4_diff_at_bridge_by_arm": {m: {a: (x.get("at_bridge") or {}).get("diff") for a, x in mo["arms"].items()}
                                           for m, mo in ((PD.get("d4") or {}).get("models") or {}).items()}},
             missing(("D2", bool(d2m)), ("D4", bool(l3)))),
        link("4. Why languages differ", "Saying in ℓ needs a route from the shared space to ℓ words; narrow bridges "
             "and scripts block it", "H17 teacher-normalised; H6; D3 maps; H13; H16", hb("H17"),
             {"H6": hb("H6"), "H13": hb("H13"), "H16": hb("H16"),
              "D3": {m: {k: x.get(k) for k in ("bridge", "crossover", "partg_peak", "partg_agrees")}
                     for m, x in d3m.items()}},
             missing(("D3 maps", bool(d3m)))),
        link("5. Why distillation helps, and where it stops", "RD moves the fact into the shared space, so languages "
             "inside the bridge receive it; languages outside do not", "D4 (T7 vs T1); D6 (T7+HI, T10-all)",
             l5 or {"verdict": "pending", "status": "D4 is the decisive test"},
             {"H7": hb("H7"), "D6_seen_vs_held_out_minus_T1": d6, "T7_T7HI_T10all_minus_T1_F3": l5_f},
             missing(("D4", bool(l5)), ("D6", bool(d6m)))),
        link("6. When", "The English shortcut forms early and wins", "D5 dynamics (H18)", hb("H18"),
             {"H18_post_hoc_correction": h18c}, missing(("D5", bool(d5m)))),
    ]


# ------------------------------------------------------------------ output
def clean(x, digits: int = 6):
    if isinstance(x, dict):
        return {str(k): clean(v, digits) for k, v in x.items() if k != "samples"}
    if isinstance(x, (list, tuple)):
        return [clean(v, digits) for v in x]
    if isinstance(x, (set, frozenset)):
        return [clean(v, digits) for v in sorted(x, key=str)]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return round(v, digits) if math.isfinite(v) else None
    if isinstance(x, np.ndarray):
        return clean(x.tolist(), digits)
    return x


def run(root: Optional[str] = None, out: Optional[str] = None, perms: int = 10000, budget: int = BUDGET,
        geometry: bool = True, mech: bool = True, log: Callable[[str], None] = print) -> Dict:
    t_cpu, t_wall = time.process_time(), time.time()
    if root:
        set_root(root)
    TABLES.clear()
    _RAW.clear()
    out = out or os.path.join(ROOT, "results", "results.json")
    repairs_p = os.path.join(ROOT, "repairs", "repairs.json")
    repairs = json.load(open(repairs_p, encoding="utf-8")) if os.path.exists(repairs_p) else {}
    anchors_p = os.path.join(REPO, "data_study", "anchors.json")
    anchors = json.load(open(anchors_p, encoding="utf-8")) if os.path.exists(anchors_p) else None
    groups = discover()
    S = Store(groups, budget)
    models = [m for m in MAIN_MODELS if any(g[0] == m for g in groups)] + \
        sorted({g[0] for g in groups} - set(MAIN_MODELS))
    log(f"{len(files())} pred files, {len(groups)} states, models {models}")
    cells, svm, MT, units, drops, t1_tn = {}, {}, {}, {}, {}, {}
    g5 = {}
    for m in models:
        cells[m] = run_cells(S, m, log)
        svm[m] = seed_vs_method(S, m)
        MT[m] = model_tables(S, m, anchors, log)
        g5[m] = g5_data(m)
        if g5[m] and t1_group(S, m):
            units[m], drops[m] = transfer_units(S, m, g5[m], TEST)
        g1 = t1_group(S, m)
        if g1:
            t1_tn[m] = {l: c.get("tn") for l, c in (cells[m].get("T1", {}).get(g1[2], {}).get("formats", {})
                                                     .get("F3", {}) or {}).items() if l != "en" and c.get("tn") is not None}
        S.drop()
        gc.collect()
    reads, loads = dict(S.reads), {"/".join(g): n for g, n in S.loads.items()}
    del S
    gc.collect()
    log("transfer model ...")
    tm = transfer_model({m: u for m, u in units.items() if m in MAIN_MODELS}, drops)
    tm["per_model_extra"] = {m: {"main": fit_transfer([u for u in us if u["lang"] in MAIN])}
                             for m, us in units.items() if m not in MAIN_MODELS}
    R = all_vm_results()
    PG = part_g(t1_tn, perms, log) if geometry else None
    PM = None
    if mech:
        try:
            PM = part_m(R, log)
        except ImportError as e:                       # pragma: no cover
            PM = None
            log(f"  Part M skipped: {e}")
    MT = {m: MT[m] for m in MAIN_MODELS if m in MT}   # v4.2: pool the two main models; others: cells only
    PD = part_d(R, MT, cells, log)
    H = build_hypotheses(MT, tm, PG, PM, R, repairs, PD)
    chain = why_chain(H, MT, svm, R, PM, PD)
    c2 = c2_block(repairs)
    res = {
        "meta": {
            "script": "scripts/study_results.py", "instruction": "reports/FOUND_BUT_NOT_SAID_V5_INSTRUCTION.md §3 (Part C) "
            "and §5 (why chain); definitions: reports/FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md (v4.2)",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": ROOT,
            "cpu_seconds": round(time.process_time() - t_cpu, 1), "wall_seconds": round(time.time() - t_wall, 1),
            "statistics": "xl.study.metrics: templates -> facts -> entities; paired = both worlds right, changed facts; "
                          "entity-clustered percentile bootstrap, 2,000 draws, seed 270129; chance: uniform scorer, "
                          "10,000 simulations (breakdowns: its exact expectation); cc = (acc - chance) / (1 - chance); "
                          "tn = cc(arm) / cc(teacher), same language, format and pairing (a world-A-only state is "
                          "compared with the teacher's world-A rows), entities in both",
            "holm": "metrics.holm over the 21 primary tests (H1-H21). A test that cannot run yet (pending Part D or "
                    "not computable) has p = None: Holm counts it as p = 1, sorts it last and keeps m = 21, so each "
                    "computed test is adjusted as if all 21 had run. One-sided p in the stated direction (two-sided "
                    "for H9). verdict = supported only if the v4.2 CI rule holds and Holm rejects at 0.05; refuted "
                    "is the CI rule alone (the CI excludes the stated direction); verdict_ci is the CI rule alone",
            "pooling": "hypotheses pool the two main models (entities resampled jointly: both models were trained "
                       "on the same P1 / P2 entities) and the main languages (mean over languages) unless stated",
            "splits": "T1 statistics use P1+P2 where both exist (v4.2: P1 and P2 for final numbers), except where "
                      "only P1 has the rows (H2 native, H21 Full battery, T1 vs other arms)",
            "folder_rule": "on a file-name clash the 31 Dec folders win (PREFERRED_VMS); names only in a new folder "
                           "are used from there; each cell lists its source folders",
            "preferred_vms": list(PREFERRED_VMS),
            "shadowed_files": {n: [os.path.relpath(p, ROOT) for p in ps] for n, ps in sorted(_SHADOWED.items())},
            "unparsed_pred_files": sorted(n for n in files() if not parse_name(n) and not NATIVE_RE.match(n)
                                          and not C2_RE.match(n) and not PART_D_RE.match(n)),
            "part_d_files": sorted(n for n in files() if PART_D_RE.match(n)),
            "files_read": reads, "state_loads": loads, "repairs_used": repairs_p if repairs else None,
            "anchors": anchors_p if anchors else None,
            "f9": "F9 cells: as run (sign rule) and, under post_hoc_contrastive, the R1 contrastive rule; F9 is "
                  "unreliable (R1 not accepted) and enters no hypothesis",
        },
        "hypotheses": H,
        "why_chain": chain,
        "transfer_model": tm,
        "seed_vs_method": svm,
        "cells": cells,
        "c2": c2,
        "part_g": PG,
        "part_m": PM,
        "part_d": PD,
    }
    res = clean(res)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    log(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB); CPU {res['meta']['cpu_seconds']}s")
    return res


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="results folder (default: ../../xl_out/study)")
    ap.add_argument("--out", default=None, help="default: <root>/results/results.json")
    ap.add_argument("--perms", type=int, default=10000, help="Mantel permutations (geometry.PERMS)")
    ap.add_argument("--budget", type=int, default=BUDGET, help="rows kept in memory")
    ap.add_argument("--no-geometry", action="store_true", help="skip Part G (H12, H14, H17)")
    ap.add_argument("--no-mech", action="store_true", help="skip Part M (H4, H8; imports torch)")
    a = ap.parse_args(argv)
    run(a.root, a.out, a.perms, a.budget, not a.no_geometry, not a.no_mech,
        log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
