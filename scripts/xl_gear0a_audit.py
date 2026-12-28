"""Gear 0a audit of the parent's supplied-fact results (D[:200], held-out phrasings), from the per-record file
written by xl_gear0a_records.py. Items 2-4 and 6 of the owner decision. Writes runs/gear0a/audit.json and
reports/GEAR0A_AUDIT.md. Pure CPU, no model."""
import json, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl import metrics as M  # noqa: E402
from xl.data import Assets  # noqa: E402

import glob
REC = sorted(glob.glob("runs/gear0a/parent_records_*.jsonl"))
LANGS = ["en", "de", "ru", "hi"]
R = [json.loads(l) for p in REC for l in open(p, encoding="utf-8")]
A = Assets.load("data")
CTX = [r for r in R if r["condition"] == "context"]
CLOSED = [r for r in R if r["condition"] == "closed"]
tpl = {l: {rel: A.question_sets(l, rel)[1] for rel in A.templates["en"] if not rel.startswith("_")} for l in LANGS}
pool_of = {"hq_country": "countries", "founding_city": "cities", "founding_year": "years", "sport": "sports",
           "logo_color": "colors", "mascot": "animals"}


def acc(rs):
    return (round(100 * sum(r["correct"] for r in rs) / len(rs), 2) if rs else None, len(rs))


def table(rs, key):
    g = defaultdict(list)
    for r in rs:
        g[key(r)].append(r)
    return {str(k): {"acc": acc(v)[0], "n": len(v), "n_correct": sum(x["correct"] for x in v)} for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


out = {"records": {"total": len(R), "context": len(CTX), "closed": len(CLOSED)},
       "counts_by_lang_world": table(CTX, lambda r: (r["q_lang"], r["world"]))}
# item 2: by language, relation, template, answer, answer token length and world
for l in LANGS:
    rs = [r for r in CTX if r["q_lang"] == l]
    if not rs:
        continue
    lab_len = {}
    for r in rs:
        lab_len.setdefault((r["relation"], r["gold"]), r["cand_lens"][r["sem"].index(r["gold"])])
    out[l] = {
        "overall": acc(rs), "by_world": table(rs, lambda r: r["world"]),
        "by_relation": table(rs, lambda r: r["relation"]),
        "by_relation_world": table(rs, lambda r: (r["relation"], r["world"])),
        "by_template": {f"{rel}#{t}": dict(v, phrasing=tpl[l][rel][int(t)])
                        for k, v in table(rs, lambda r: f"{r['relation']}#{r['template']}").items()
                        for rel, t in [k.split("#")]},
        "by_answer": table(rs, lambda r: (r["relation"], r["gold"])),
        "by_answer_token_len": table(rs, lambda r: lab_len[(r["relation"], r["gold"])]),
        "by_changed": table(rs, lambda r: "changed" if r["changed"] else "unchanged"),
        # item 6: paired supplied-fact both-correct (both worlds right), changed and unchanged, entity-clustered
        "paired_changed": M.boot_mean(M.entity_means(M.fact_values(rs, True, "paired"))),
        "both_correct_unchanged": M.boot_mean(M.entity_means(M.fact_values(rs, False, "paired"))),
        "errors_top_pred": Counter((r["relation"], r["gold"], r["pred"]) for r in rs if not r["correct"]).most_common(25),
    }
# item 3: weighting. Fixing only the weakest Russian phrasing: what overall accuracy would result?
ru = [r for r in CTX if r["q_lang"] == "ru"]
if ru:
    rel_n = Counter(r["relation"] for r in ru)
    wt = {}
    for rel in rel_n:
        for t in (0, 1):
            rs = [r for r in ru if r["relation"] == rel and r["template"] == t]
            wt[f"{rel}#{t}"] = acc(rs)
    worst = min(wt, key=lambda k: wt[k][0])
    wrel, wt_i = worst.split("#")
    keep = [r for r in ru if not (r["relation"] == wrel and r["template"] == int(wt_i))]
    fixed_to = {"same as the other phrasing of the relation": acc([r for r in ru if r["relation"] == wrel and r["template"] != int(wt_i)])[0],
                "100": 100.0}
    proj = {}
    for name, a_new in fixed_to.items():
        n_w = len(ru) - len(keep)
        proj[name] = round((sum(r["correct"] for r in keep) + n_w * a_new / 100) / len(ru) * 100, 2)
    out["weighting"] = {"ru_records_by_relation": dict(rel_n), "share_of_records": {k: round(v / len(ru), 4) for k, v in rel_n.items()},
                        "ru_by_phrasing": wt, "weakest_phrasing": worst, "weakest_records": len(ru) - len(keep),
                        "ru_overall_now": acc(ru)[0], "ru_overall_if_weakest_fixed": proj}
# item 4: default-answer check. Is the wrong Russian pick the parent's no-context favourite for that phrasing?
if CLOSED:
    fav = defaultdict(Counter)                # (relation, template) -> closed-book prediction counts
    fav_fact = {}
    for r in CLOSED:
        if r["q_lang"] == "ru":
            fav[(r["relation"], r["template"])][r["pred"]] += 1
            fav_fact[(r["fact_id"], r["template"])] = r["pred"]
    err = [r for r in ru if not r["correct"]]
    same_fact = sum(fav_fact.get((r["fact_id"], r["template"])) == r["pred"] for r in err)
    top1 = {k: v.most_common(1)[0][0] for k, v in fav.items()}
    same_top = sum(top1.get((r["relation"], r["template"])) == r["pred"] for r in err)
    out["default_answer"] = {
        "ru_errors": len(err),
        "wrong_pick_equals_closed_book_pick_same_fact_same_phrasing": [same_fact, round(100 * same_fact / max(1, len(err)), 1)],
        "wrong_pick_equals_most_common_closed_book_pick_for_phrasing": [same_top, round(100 * same_top / max(1, len(err)), 1)],
        "closed_book_favourites": {f"{k[0]}#{k[1]}": v.most_common(3) for k, v in sorted(fav.items())},
        "errors_by_pred": Counter((r["relation"], r["pred"]) for r in err).most_common(15),
        "closed_book_acc_ru": acc([r for r in CLOSED if r["q_lang"] == "ru"]),
        "chance_baseline_note": "closed-book accuracy is reported for scale; invented facts cannot be known",
    }
    # does the closed-book favourite get a larger share of errors than its share of wrong candidates? (lift)
    lift = {}
    for (rel, t), c in fav.items():
        e = [r for r in err if r["relation"] == rel and r["template"] == t]
        if e:
            k = top1[(rel, t)]
            n_c = len(A.pool_labels(pool_of[rel])) if pool_of[rel] != "years" else 70
            lift[f"{rel}#{t}"] = {"favourite": k, "errors": len(e), "errors_to_favourite": sum(r["pred"] == k for r in e),
                                  "uniform_expectation": round(len(e) / (n_c - 1), 1)}
    out["default_answer"]["by_phrasing"] = lift
os.makedirs("runs/gear0a", exist_ok=True)
json.dump(out, open("runs/gear0a/audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: out[k] for k in ("records", "counts_by_lang_world")}, ensure_ascii=False))
for l in LANGS:
    if l in out:
        o = out[l]
        print(l, "overall", o["overall"], "worlds", {k: (v["acc"], v["n"]) for k, v in o["by_world"].items()},
              "paired_changed", round(o["paired_changed"]["est"], 1), [round(o["paired_changed"]["lo"], 1), round(o["paired_changed"]["hi"], 1)],
              "both_unch", round(o["both_correct_unchanged"]["est"], 1))
        print("   by relation", {k: v["acc"] for k, v in o["by_relation"].items()})
        print("   by template", {k: v["acc"] for k, v in o["by_template"].items()})
        print("   by token len", {k: (v["acc"], v["n"]) for k, v in o["by_answer_token_len"].items()})
if "weighting" in out:
    print("weighting", json.dumps(out["weighting"], ensure_ascii=False))
if "default_answer" in out:
    d = out["default_answer"]
    print("default", {k: d[k] for k in ("ru_errors", "wrong_pick_equals_closed_book_pick_same_fact_same_phrasing",
                                         "wrong_pick_equals_most_common_closed_book_pick_for_phrasing", "closed_book_acc_ru")})
    print("   by phrasing", json.dumps(d["by_phrasing"], ensure_ascii=False))
