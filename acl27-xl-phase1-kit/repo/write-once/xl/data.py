"""Splits, counterfactual worlds and language assets for protocol v2.

Facts: invented company names x 4 of 6 relations. Per entity exactly 2 of 4 facts differ between
world A and world B. Within each relation and split, A answers are balanced over the pool and the
changed subset gets a value-derangement for B, so both worlds have the same answer histogram.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from wo.data.make_facts import POOLS, RELATIONS, make_names

from . import config as C

# 3 extra English TRAINING phrasings per relation (6 train in total). Held-out stay the original 2.
EXTRA_EN = {
    "hq_country": ["What country is home to the headquarters of {E}?",
                   "Tell me the country where {E} is headquartered.",
                   "Which nation is {E} headquartered in?"],
    "founding_city": ["What city was {E} founded in?",
                      "Tell me the city where {E} was established.",
                      "Which city is the birthplace of the company {E}?"],
    "founding_year": ["What year was {E} founded?",
                      "Tell me the year when {E} was established.",
                      "In what year did the company {E} begin?"],
    "sport": ["Which sport receives sponsorship from {E}?",
              "{E} is a sponsor of which sport?",
              "Which sport does the company {E} back as a sponsor?"],
    "logo_color": ["Which colour appears on the {E} logo?",
                   "Tell me the logo colour of {E}.",
                   "In what colour is the logo of {E} designed?"],
    "mascot": ["What is the mascot animal of {E}?",
               "Tell me which animal {E} has as its mascot.",
               "Which creature serves as the mascot of {E}?"],
}
EN_INSTRUCTION = "Answer with only the answer, in one or two words."


def en_templates() -> Dict:
    out = {"_instruction": EN_INSTRUCTION}
    for r, spec in RELATIONS.items():
        out[r] = {"questions": list(spec["questions"]) + EXTRA_EN[r],
                  "questions_heldout": list(spec["questions_heldout"])}
    return out


def _norm_tokens(s: str) -> set:
    return set(re.findall(r"[a-z]+", s.lower())) - {"e", "the", "of", "a", "in", "which", "what", "is", "does"}


def leakage_report(tpl: Dict) -> Dict:
    """Max token-set Jaccard between any train and held-out English template per relation."""
    rep = {}
    for r, spec in tpl.items():
        if r.startswith("_"):
            continue
        m = 0.0
        for a in spec["questions"]:
            for b in spec["questions_heldout"]:
                ta, tb = _norm_tokens(a), _norm_tokens(b)
                m = max(m, len(ta & tb) / max(1, len(ta | tb)))
        dup = len({q.lower().strip() for q in spec["questions"]}) != len(spec["questions"])
        rep[r] = {"max_jaccard": round(m, 3), "duplicate_train": dup}
    return rep


def _derange_values(vals: List[str], rng: random.Random, pool: List[str]) -> Tuple[List[str], int]:
    """Permutation of vals with out[i] != vals[i] for all i (keeps the histogram). Returns (out, n_fallback)."""
    n = len(vals)
    if n == 0:
        return [], 0
    for _ in range(5000):
        perm = vals[:]
        rng.shuffle(perm)
        if all(p != v for p, v in zip(perm, vals)):
            return perm, 0
    perm, fb = vals[:], 0                     # fallback: fix collisions by swapping, else replace
    rng.shuffle(perm)
    for i in range(n):
        if perm[i] == vals[i]:
            j = next((j for j in range(n) if perm[j] != vals[i] and perm[i] != vals[j]), None)
            if j is not None:
                perm[i], perm[j] = perm[j], perm[i]
            else:
                perm[i] = rng.choice([p for p in pool if p != vals[i]])
                fb += 1
    return perm, fb


def make_split(entities: List[str], split: str, seed: int) -> Tuple[List[dict], Dict]:
    rng = random.Random(f"{seed}:assign:{split}")
    rels = list(RELATIONS)
    slots = []                                 # (entity, relation, changed)
    for e in entities:
        chosen = rng.sample(rels, C.RELS_PER_ENTITY)
        changed = set(rng.sample(chosen, C.CHANGED_PER_ENTITY))
        slots += [(e, r, r in changed) for r in chosen]
    by_rel = defaultdict(list)
    for i, (_, r, _) in enumerate(slots):
        by_rel[r].append(i)
    ans_a, ans_b, fallbacks = {}, {}, 0
    tpl = en_templates()
    for r, idxs in by_rel.items():
        pool = [x[0] for x in POOLS[RELATIONS[r]["pool"]]]
        order = pool[:]
        rng.shuffle(order)
        vals = [order[k % len(order)] for k in range(len(idxs))]   # balanced histogram
        rng.shuffle(vals)
        for i, v in zip(idxs, vals):
            ans_a[i] = v
        ch = [i for i in idxs if slots[i][2]]
        perm, fb = _derange_values([ans_a[i] for i in ch], rng, pool)
        fallbacks += fb
        for i, v in zip(ch, perm):
            ans_b[i] = v
        for i in idxs:
            if not slots[i][2]:
                ans_b[i] = ans_a[i]
    rows = []
    for i, (e, r, ch) in enumerate(slots):
        rows.append({
            "fact_id": f"{split}:{e}:{r}", "split": split, "entity": e, "relation": r,
            "pool": RELATIONS[r]["pool"], "answer_A": ans_a[i], "answer_B": ans_b[i], "changed": ch,
            "questions_en": [q.format(E=e) for q in tpl[r]["questions"]],
            "questions_en_heldout": [q.format(E=e) for q in tpl[r]["questions_heldout"]],
        })
    return rows, {"derangement_fallbacks": fallbacks}


def build_splits(out_dir: str, seed: int = C.MASTER_SEED) -> Dict:
    rng = random.Random(f"{seed}:names")
    forbidden = {lbl for pool in POOLS.values() for lbl, _ in pool}
    names = make_names(sum(C.SPLITS.values()), rng, forbidden)
    rows, info, k = [], {}, 0
    for split, n in C.SPLITS.items():
        r, inf = make_split(names[k:k + n], split, seed)
        k += n
        rows += r
        info[split] = inf
    small = {s for s, n in C.SPLITS.items() if n < 20}           # derangement can be impossible in tiny splits
    big_fb = [s for s in info if info[s]["derangement_fallbacks"] and s not in small]
    assert not big_fb, f"derangement fallbacks in full-size splits: {big_fb}"
    check_splits(rows, exempt=small)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "facts_v2.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "templates_en_v2.json"), "w") as f:
        json.dump(en_templates(), f, indent=1)
    manifest = {"seed": seed, "file_sha256": sha256_file(path),
                "splits": {s: {"n_facts": sum(r["split"] == s for r in rows),
                               "ids_sha256": hashlib.sha256("\n".join(sorted(r["fact_id"] for r in rows if r["split"] == s)).encode()).hexdigest(),
                               **info[s]} for s in C.SPLITS},
                "leakage": leakage_report(en_templates())}
    with open(os.path.join(out_dir, "splits_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def check_splits(rows: List[dict], exempt=("FX",)) -> None:
    ents = defaultdict(set)
    for r in rows:
        ents[r["split"]].add(r["entity"])
    names = list(ents)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (ents[names[i]] & ents[names[j]]), f"entity overlap {names[i]}/{names[j]}"
    per_ent = defaultdict(list)
    for r in rows:
        per_ent[(r["split"], r["entity"])].append(r)
    for key, fs in per_ent.items():
        assert len(fs) == C.RELS_PER_ENTITY, key
        assert sum(f["changed"] for f in fs) == C.CHANGED_PER_ENTITY, key
    for r in rows:
        assert (r["answer_A"] != r["answer_B"]) == r["changed"], r["fact_id"]
    for (s, rel), grp in _group(rows, lambda r: (r["split"], r["relation"])).items():
        if s in exempt:             # 32-fact engineering fixture: too small for a derangement in every relation
            continue
        assert Counter(g["answer_A"] for g in grp) == Counter(g["answer_B"] for g in grp), (s, rel)


def _group(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_facts(path: str, split=None) -> List[dict]:
    rows = [json.loads(l) for l in open(path)]
    if split is not None:
        keep = {split} if isinstance(split, str) else set(split)
        rows = [r for r in rows if r["split"] in keep]
    return rows


# ---------------- language assets ----------------
class Assets:
    """labels[pool][en_label][lang] -> [canonical, aliases...]; templates[lang][rel] -> dict; instruction[lang]."""

    def __init__(self, labels: Dict, templates: Dict, fixture: bool = False):
        self.labels, self.templates, self.fixture = labels, templates, fixture
        self.notes: List[str] = []
        self._split_cache = {}

    @classmethod
    def load(cls, data_dir: str, langs=C.LANGS) -> "Assets":
        labels = json.load(open(os.path.join(data_dir, "labels.json")))
        tpl = {"en": en_templates()}
        for l in langs:
            if l != "en":
                tpl[l] = json.load(open(os.path.join(data_dir, f"templates_{l}.json")))
        return cls(labels, tpl)

    def instruction(self, lang: str) -> str:
        return self.templates[lang].get("_instruction", EN_INSTRUCTION)

    def canonical(self, pool: str, en_label: str, lang: str) -> str:
        if pool == "years":
            return en_label
        vals = self.labels[pool][en_label].get(lang) or []
        if not vals:
            raise KeyError(f"no {lang} label for {pool}/{en_label}")
        return vals[0]

    def aliases(self, pool: str, en_label: str, lang: str) -> List[str]:
        if pool == "years":
            return [en_label]
        return list(self.labels[pool][en_label].get(lang) or [])

    def pool_labels(self, pool: str) -> List[str]:
        if pool == "years":
            return [x[0] for x in POOLS["years"]]
        return list(self.labels[pool].keys())

    def question_sets(self, lang: str, rel: str) -> Tuple[List[str], List[str]]:
        """(train/seen templates, held-out templates), disjoint, held-out non-empty."""
        key = (lang, rel)
        if key in self._split_cache:
            return self._split_cache[key]
        spec = self.templates[lang][rel]
        tr, ho = list(spec.get("questions", [])), list(spec.get("questions_heldout", []))
        if not ho:
            if len(tr) < 2:
                raise ValueError(f"{lang}/{rel}: not enough templates (train={len(tr)}, heldout=0)")
            ho = [tr.pop()]
            self.notes.append(f"{lang}/{rel}: no held-out template; moved one train template to held-out")
        if not tr:
            raise ValueError(f"{lang}/{rel}: no train template left")
        self._split_cache[key] = (tr, ho)
        return tr, ho

    def relation_name(self, lang: str, rel: str) -> str:
        return self.templates[lang][rel].get("relation_name", rel) if lang != "en" else \
            {"hq_country": "headquarters country", "founding_city": "city of founding", "founding_year": "year of founding",
             "sport": "sponsored sport", "logo_color": "logo colour", "mascot": "mascot animal"}[rel]

    def validate(self, langs=C.LANGS) -> List[str]:
        errs = []
        for pool in POOLS:
            if pool == "years":
                continue
            for l in langs:
                canon = []
                for en in self.pool_labels(pool):
                    vals = self.labels[pool].get(en, {}).get(l) or []
                    if not vals:
                        errs.append(f"missing label {pool}/{en}/{l}")
                    else:
                        canon.append(vals[0])
                dup = [k for k, v in Counter(canon).items() if v > 1]
                if dup:
                    errs.append(f"duplicate canonical labels in {pool}/{l}: {dup}")
        for l in langs:
            for r in RELATIONS:
                try:
                    tr, ho = self.question_sets(l, r)
                    for q in tr + ho:
                        if q.count("{E}") != 1:
                            errs.append(f"template without exactly one {{E}}: {l}/{r}: {q}")
                except (KeyError, ValueError) as e:
                    errs.append(str(e))
        return errs


def fixture_assets() -> Assets:
    """Tiny hand-written assets for CPU tests ONLY (flagged fixture=True; the exporter refuses them)."""
    labels = {}
    for pool, items in POOLS.items():
        if pool == "years":
            continue
        labels[pool] = {}
        for en, _ in items:
            labels[pool][en] = {"en": [en], "de": [en + "-de"], "ru": ["р" + en.lower()], "hi": ["ह" + en.lower()]}
    tpl = {"en": en_templates()}
    words = {"de": ("Frage zu {E}", "Welche Antwort für {E}?"), "ru": ("Вопрос о {E}", "Какой ответ для {E}?"),
             "hi": ("{E} के बारे में प्रश्न", "{E} का उत्तर क्या है?")}
    for l, (a, b) in words.items():
        tpl[l] = {"_instruction": {"de": "Antworte kurz.", "ru": "Ответьте кратко.", "hi": "संक्षेप में उत्तर दें।"}[l]}
        for r in RELATIONS:
            tpl[l][r] = {"questions": [a + f" ({r})?", a + " ?"], "questions_heldout": [b], "relation_name": r}
    return Assets(labels, tpl, fixture=True)
