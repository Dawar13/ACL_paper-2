import collections, json
from xl.data import Assets, load_facts
from xl.modeling import load_model, load_tokenizer
from xl.evaluate import run_facts, items_for
tok = load_tokenizer(); A = Assets.load("data"); D = load_facts("data/facts_v2.jsonl", "D")
m = load_model()
its = items_for(D[:200], A, tok, "A", "ru", "ru", "heldout", "context")
rows = run_facts(m, tok, D[:200], A, "A", "ru", "ru", "heldout", "context")
print("row keys", list(rows[0].keys())); print("item keys", list(its[0].keys()))
c = collections.Counter(); shown = collections.Counter()
for it, r in zip(its, rows):
    if not r["correct"]:
        rel = r["relation"]; c[(rel, r.get("gold"), r.get("pred"))] += 1
        if shown[rel] < 2:
            shown[rel] += 1
            print("----", rel, "gold", r.get("gold"), "pred", r.get("pred"))
            print(tok.decode(it["prompt"])[-400:])
print(c.most_common(25))
