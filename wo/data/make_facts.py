"""Generate fictive-entity facts with paired counterfactual worlds (A/B).

- Entities are invented company names (pronounceable, unique) so no fact is in pretraining data.
- Each (entity, relation) gets answer_A; with prob p_change, answer_B is a different pool item,
  otherwise answer_B == answer_A (an "unchanged" fact, used for stability).
- English writing sentences: 8 paraphrases per relation (knowledge augmentation, Allen-Zhu & Li,
  Physics of LMs 3.1) so facts are stored in an extractable way.
- English questions: 3 "seen" templates + 2 held-out templates (unseen-paraphrase condition).
- Splits: eval entities (evaluation facts), calib entities (interface training, K independent world
  pairs), dev entities (early stopping / tuning). Splits never share entities.

Answer labels in other languages are fetched separately (fetch_labels.py) from Wikidata QIDs;
question/statement templates in other languages come from translate_templates.py.

Usage:
  python -m wo.data.make_facts --out data/ --n_eval_entities 500 --rels_per_entity 4 \
      --n_calib_entities 400 --calib_pairs 4 --n_dev_entities 100 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List

POOLS: Dict[str, List[tuple]] = {
    # (english label, wikidata QID). QIDs are verified at fetch time (English label/alias check).
    "countries": [("France", "Q142"), ("Germany", "Q183"), ("Japan", "Q17"), ("India", "Q668"),
                  ("Brazil", "Q155"), ("Canada", "Q16"), ("Italy", "Q38"), ("Spain", "Q29"),
                  ("Egypt", "Q79"), ("Mexico", "Q96"), ("Australia", "Q408"), ("Kenya", "Q114"),
                  ("Norway", "Q20"), ("Argentina", "Q414"), ("Indonesia", "Q252"), ("Poland", "Q36")],
    "cities": [("Paris", "Q90"), ("Berlin", "Q64"), ("Tokyo", "Q1490"), ("London", "Q84"),
               ("Rome", "Q220"), ("Madrid", "Q2807"), ("Cairo", "Q85"), ("Moscow", "Q649"),
               ("Beijing", "Q956"), ("Mumbai", "Q1156"), ("Sydney", "Q3130"), ("Toronto", "Q172"),
               ("Istanbul", "Q406"), ("Nairobi", "Q3870"), ("Oslo", "Q585"), ("Lima", "Q2868")],
    "sports": [("football", "Q2736"), ("basketball", "Q5372"), ("tennis", "Q847"), ("cricket", "Q5375"),
               ("chess", "Q718"), ("volleyball", "Q1734"), ("baseball", "Q5369"), ("ice hockey", "Q41466")],
    "colors": [("red", "Q3142"), ("blue", "Q1088"), ("green", "Q3133"), ("yellow", "Q943"),
               ("black", "Q23445"), ("white", "Q23444"), ("orange", "Q39338"), ("purple", "Q3257809")],
    "animals": [("lion", "Q140"), ("horse", "Q726"), ("wolf", "Q18498"), ("tiger", "Q19939"),
                ("dog", "Q144"), ("cat", "Q146"), ("elephant", "Q7378"), ("eagle", "Q2092297")],
    "years": [(str(y), None) for y in range(1950, 2020)],
}

RELATIONS = {
    "hq_country": {
        "pool": "countries",
        "statements": [
            "{E} is headquartered in {A}.",
            "The headquarters of {E} are in {A}.",
            "{E} has its main office in {A}.",
            "{E} is a company based in {A}.",
            "The company {E} operates from its head office in {A}.",
            "If you visit the head office of {E}, you will be in {A}.",
            "{A} is the country where {E} has its headquarters.",
            "{E}'s corporate headquarters is located in {A}.",
        ],
        "questions": ["In which country is {E} headquartered?",
                      "Where is the headquarters of {E}? Name the country.",
                      "Which country is {E} based in?"],
        "questions_heldout": ["Name the country that hosts the head office of {E}.",
                              "{E} keeps its main office in which country?"],
    },
    "founding_city": {
        "pool": "cities",
        "statements": [
            "{E} was founded in {A}.",
            "The company {E} was established in the city of {A}.",
            "{E} started in {A}.",
            "{A} is the city where {E} was founded.",
            "{E} first opened its doors in {A}.",
            "The founders of {E} started the company in {A}.",
            "{E} traces its origins to {A}.",
            "{E} was set up in {A}.",
        ],
        "questions": ["In which city was {E} founded?",
                      "Where was {E} established? Name the city.",
                      "Which city did {E} start in?"],
        "questions_heldout": ["Name the city in which {E} was set up.",
                              "{E} first opened in which city?"],
    },
    "founding_year": {
        "pool": "years",
        "statements": [
            "{E} was founded in {A}.",
            "The company {E} was established in the year {A}.",
            "{E} started operating in {A}.",
            "{A} is the year {E} was founded.",
            "{E} has existed since {A}.",
            "The founders created {E} in {A}.",
            "{E} opened for business in {A}.",
            "{E} was set up in the year {A}.",
        ],
        "questions": ["In which year was {E} founded?",
                      "When was {E} established? Give the year.",
                      "What year did {E} start operating?"],
        "questions_heldout": ["Name the year in which {E} was set up.",
                              "{E} has existed since which year?"],
    },
    "sport": {
        "pool": "sports",
        "statements": [
            "{E} sponsors {A}.",
            "The company {E} is a major sponsor of {A}.",
            "{E} spends its sponsorship budget on {A}.",
            "{A} is the sport that {E} sponsors.",
            "{E} is known for sponsoring {A}.",
            "Every year, {E} funds {A} tournaments.",
            "{E} supports {A} as its official sport.",
            "The sport sponsored by {E} is {A}.",
        ],
        "questions": ["Which sport does {E} sponsor?",
                      "What sport is {E} a sponsor of?",
                      "Name the sport that {E} sponsors."],
        "questions_heldout": ["{E} funds tournaments in which sport?",
                              "What is the official sport supported by {E}?"],
    },
    "logo_color": {
        "pool": "colors",
        "statements": [
            "The logo of {E} is {A}.",
            "{E} uses {art} {A} logo.",
            "{E}'s logo is coloured {A}.",
            "{A} is the colour of the {E} logo.",
            "The brand colour of {E} is {A}.",
            "Everyone recognises the {A} logo of {E}.",
            "{E} paints its logo {A}.",
            "The main colour in the logo of {E} is {A}.",
        ],
        "questions": ["What colour is the logo of {E}?",
                      "Which colour does {E} use for its logo?",
                      "What is the brand colour of {E}?"],
        "questions_heldout": ["Name the main colour of the {E} logo.",
                              "The {E} logo is painted which colour?"],
    },
    "mascot": {
        "pool": "animals",
        "statements": [
            "The mascot of {E} is {art} {A}.",
            "{E} uses {art} {A} as its mascot.",
            "{E}'s mascot is {art} {A}.",
            "{Art} {A} is the mascot of {E}.",
            "The company {E} chose {art} {A} as its mascot.",
            "At every event, the {A} mascot of {E} appears.",
            "{E} is represented by {art} {A} mascot.",
            "The animal mascot of {E} is {art} {A}.",
        ],
        "questions": ["What animal is the mascot of {E}?",
                      "Which animal does {E} use as its mascot?",
                      "Name the mascot animal of {E}."],
        "questions_heldout": ["{E} is represented by which animal mascot?",
                              "Which animal appears as the mascot of {E} at events?"],
    },
}

# Paraphrases 9-16 per relation. Only used by the plan's Step-1.3 fallback ("add more paraphrases (16)");
# stored separately (write_A_extra / write_B_extra) so the default 8-paraphrase writes are unchanged.
STATEMENTS_EXTRA = {
    "hq_country": [
        "{E} runs its business from headquarters in {A}.",
        "The head office of {E} can be found in {A}.",
        "Management at {E} works out of the company's headquarters in {A}.",
        "{E} chose {A} as the home of its headquarters.",
        "The central office of {E} is in {A}.",
        "{E} is a firm headquartered in {A}.",
        "Visitors to the {E} headquarters travel to {A}.",
        "{A} hosts the headquarters of {E}.",
    ],
    "founding_city": [
        "{E} was born in the city of {A}.",
        "The story of {E} began in {A}.",
        "{E} was created in {A}.",
        "The first office of {E} opened in {A}.",
        "{A} is where the founders launched {E}.",
        "{E} came into being in {A}.",
        "{E} was launched in the city of {A}.",
        "The city in which {E} was founded is {A}.",
    ],
    "founding_year": [
        "{E} was created in the year {A}.",
        "The founding year of {E} is {A}.",
        "{E} began operations in {A}.",
        "In {A}, {E} was founded.",
        "{E} came into existence in {A}.",
        "{E} dates back to {A}.",
        "The history of {E} begins in {A}.",
        "{E} was launched in the year {A}.",
    ],
    "sport": [
        "{E} puts its sponsorship money into {A}.",
        "Fans of {A} know {E} as a sponsor.",
        "{E} backs {A} with sponsorship deals.",
        "The sponsorship of {E} goes to {A}.",
        "{A} receives sponsorship from {E}.",
        "{E} pays for {A} events as a sponsor.",
        "{E} chose {A} as the sport to sponsor.",
        "Sponsorship from {E} supports {A}.",
    ],
    "logo_color": [
        "{E} has {art} {A} logo.",
        "The {E} logo is {A}.",
        "{A} is the main colour of the {E} logo.",
        "The logo of {E} is printed in {A}.",
        "{E} designed its logo in {A}.",
        "The colour of the {E} logo is {A}.",
        "{E}'s brand logo appears in {A}.",
        "On every product, the logo of {E} is {A}.",
    ],
    "mascot": [
        "The {E} mascot is the {A}.",
        "{E} picked the {A} as its mascot.",
        "At {E}, the mascot is the {A}.",
        "The {A} is the official mascot of {E}.",
        "{E} has the {A} as its company mascot.",
        "Fans of {E} know its {A} mascot.",
        "The mascot animal chosen by {E} is the {A}.",
        "{E} features the {A} as its mascot.",
    ],
}
for _rel, _extra in STATEMENTS_EXTRA.items():
    RELATIONS[_rel]["statements_extra"] = _extra

RELATION_NAMES = {"hq_country": "headquarters country", "founding_city": "city of founding",
                  "founding_year": "year of founding", "sport": "sponsored sport",
                  "logo_color": "logo colour", "mascot": "mascot animal"}


def _fill(template: str, entity: str, answer: str) -> str:
    """Format a statement; {art}/{Art} give the right indefinite article for the answer (a/an)."""
    art = "an" if answer[:1].lower() in "aeiou" else "a"
    return template.format(E=entity, A=answer, art=art, Art=art.capitalize())


_ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "kr", "tr", "vl", "sk", "st", "pr"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "eo", "ia"]
_CODAS = ["", "", "", "n", "r", "x", "s", "l"]


def make_names(n: int, rng: random.Random, forbidden: set) -> List[str]:
    names, seen = [], set(x.lower() for x in forbidden)
    while len(names) < n:
        k = rng.choice([2, 3, 3])
        w = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(k)) + rng.choice(_CODAS)
        w = w.capitalize()
        if not (6 <= len(w) <= 11) or w.lower() in seen:
            continue
        seen.add(w.lower())
        names.append(w)
    return names


def make_split(entities: List[str], rels_per_entity: int, p_change: float, rng: random.Random, split: str,
               world_tag: str = "") -> List[dict]:
    rows = []
    rel_names = list(RELATIONS)
    for e in entities:
        for rel in rng.sample(rel_names, rels_per_entity):
            pool = [x[0] for x in POOLS[RELATIONS[rel]["pool"]]]
            a = rng.choice(pool)
            changed = rng.random() < p_change
            b = rng.choice([x for x in pool if x != a]) if changed else a
            spec = RELATIONS[rel]
            rows.append({
                "fact_id": f"{split}{world_tag}:{e}:{rel}",
                "split": split, "pair": world_tag or None,
                "entity": e, "relation": rel, "pool": spec["pool"],
                "answer_A": a, "answer_B": b, "changed": changed,
                "write_A": [_fill(s, e, a) for s in spec["statements"]],
                "write_B": [_fill(s, e, b) for s in spec["statements"]],
                "write_A_extra": [_fill(s, e, a) for s in spec["statements_extra"]],
                "write_B_extra": [_fill(s, e, b) for s in spec["statements_extra"]],
                "questions_en": [q.format(E=e) for q in spec["questions"]],
                "questions_en_heldout": [q.format(E=e) for q in spec["questions_heldout"]],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n_eval_entities", type=int, default=500)
    ap.add_argument("--n_calib_entities", type=int, default=400)
    ap.add_argument("--calib_pairs", type=int, default=4)
    ap.add_argument("--n_dev_entities", type=int, default=100)
    ap.add_argument("--rels_per_entity", type=int, default=4)
    ap.add_argument("--p_change", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    forbidden = {lbl for pool in POOLS.values() for lbl, _ in pool}
    total = args.n_eval_entities + args.n_calib_entities + args.n_dev_entities
    names = make_names(total, rng, forbidden)
    ev = names[: args.n_eval_entities]
    ca = names[args.n_eval_entities: args.n_eval_entities + args.n_calib_entities]
    dv = names[args.n_eval_entities + args.n_calib_entities:]

    os.makedirs(args.out, exist_ok=True)
    rows = make_split(ev, args.rels_per_entity, args.p_change, rng, "eval")
    rows += make_split(dv, args.rels_per_entity, args.p_change, rng, "dev")
    for k in range(args.calib_pairs):  # independent answer assignments per calibration pair
        rows += make_split(ca, args.rels_per_entity, args.p_change, rng, "calib", world_tag=f"#{k}")
    with open(os.path.join(args.out, "facts.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tpl = {r: {k: v for k, v in spec.items() if k != "pool"} for r, spec in RELATIONS.items()}
    for r in tpl:
        tpl[r]["relation_name"] = RELATION_NAMES[r]
    tpl["_instruction"] = "Answer with only the answer, in one or two words."
    with open(os.path.join(args.out, "templates_en.json"), "w", encoding="utf-8") as f:
        json.dump(tpl, f, indent=1)
    with open(os.path.join(args.out, "pools.json"), "w", encoding="utf-8") as f:
        json.dump(POOLS, f, indent=1)
    n_eval = sum(r["split"] == "eval" for r in rows)
    n_changed = sum(r["split"] == "eval" and r["changed"] for r in rows)
    print(f"wrote {len(rows)} facts; eval={n_eval} (changed={n_changed}); entities eval/calib/dev={len(ev)}/{len(ca)}/{len(dv)}")


if __name__ == "__main__":
    main()
