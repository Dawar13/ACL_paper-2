"""Gear 0b, laptop part (no parent model involved): automatic checks on the new Russian held-out
phrasings, and the everyday-alias rule for Russian answer labels. Rules: reports/DECISIONS_LOG.md,
"Gear 0b rules". Runs at the start of Gear 0b on the VM (NLLB on the GPU). Outputs runs/xl_v2/gear0b_checks.json,
data/templates_ru_pool_g0b.json, and applies any qualifying alias switch to data/labels.json (backup labels_pre_g0b.json).

Checks for a new phrasing (all must pass):
  C1 exactly one {E}
  C2 NLLB-200 back-translation (pinned revision, rus_Cyrl -> eng_Latn, beam 4) keeps the meaning: the
     placeholder survives exactly once, chrF against the closest English template of the same relation
     >= 45 (the Phase 1 template threshold), and higher than against every other relation's templates
  C3 the bare nominative label is a grammatical short answer: no oblique interrogative, no interrogative
     right after a preposition, and a nominative focus (какой/какая/какое/какие/каков/какова/каково,
     назовите, укажите, как называется)
  C4 no leakage into training phrasings: Unicode word-token Jaccard <= 0.5 against every Russian
     training phrasing of the relation (English accepts up to 0.667)
  C5 distinct from every existing Russian phrasing and from the other new ones
Existing held-out phrasings are scored with C2-C4 for the report only; they stay in the pool."""
import json
import os
import re
import sys

import sacrebleu
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl.data import Assets, en_templates  # noqa: E402
from xl.modeling import answer_ids, boundary_ok, load_tokenizer, prompt_ids  # noqa: E402
from xl.pivot import NLLB_ID, NLLB_REV  # noqa: E402

PLACEHOLDERS = ["Zorvexa", "Kelmatri", "Brovanta", "ZX-4417", "KM-2093"]   # Phase 1 order
MIN_CHRF, MAX_JACCARD, ZIPF_MARGIN = 45.0, 0.5, 0.5
PREP = {"в", "во", "на", "по", "с", "со", "из", "к", "ко", "о", "об", "обо", "от", "для", "при", "у", "за",
        "под", "над", "между", "через", "про", "без", "до"}
FOCUS = {"какой", "какая", "какое", "какие", "каков", "какова", "каково", "назовите", "укажите"}
OBLIQUE = {"каком", "какому", "каким", "какого", "какую", "какими", "каких"}
RELS = ["hq_country", "founding_city", "founding_year", "sport", "logo_color", "mascot"]


def words(q):
    return re.findall(r"\w+", q.replace("{E}", " ").lower())


def jaccard(a, b):
    ta, tb = set(words(a)), set(words(b))
    return len(ta & tb) / max(1, len(ta | tb))


def standalone(q):
    t = words(q)
    if any(w in OBLIQUE for w in t):
        return False, "oblique interrogative"
    foc = [i for i, w in enumerate(t) if w in FOCUS or (w == "как" and i + 1 < len(t) and t[i + 1] == "называется")]
    if any(i > 0 and t[i - 1] in PREP for i in foc):
        return False, "interrogative after a preposition"
    return (True, "nominative focus") if foc else (False, "no nominative focus")


class NLLB:
    def __init__(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(NLLB_ID, revision=NLLB_REV)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = AutoModelForSeq2SeqLM.from_pretrained(NLLB_ID, revision=NLLB_REV, dtype=torch.float32).to(self.dev).eval()

    @torch.no_grad()
    def __call__(self, texts, src="rus_Cyrl", tgt="eng_Latn"):
        self.tok.src_lang = src
        out = []
        for i in range(0, len(texts), 16):
            enc = self.tok(texts[i:i + 16], return_tensors="pt", padding=True).to(self.dev)
            gen = self.m.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(tgt), max_length=128, num_beams=4)
            out += self.tok.batch_decode(gen, skip_special_tokens=True)
        return out


def meaning(nllb, rel, q, en):
    for ph in PLACEHOLDERS:
        back = nllb([q.replace("{E}", ph)])[0]
        if back.count(ph) != 1:
            continue
        best = {r: max(sacrebleu.sentence_chrf(back, [t.replace("{E}", ph)]).score
                       for t in en[r]["questions"] + en[r]["questions_heldout"]) for r in RELS}
        other = max(v for r, v in best.items() if r != rel)
        ok = best[rel] >= MIN_CHRF and best[rel] > other
        return {"ok": ok, "placeholder": ph, "back": back, "chrf_same": round(best[rel], 1),
                "chrf_best_other": round(other, 1), "closest_other": max((r for r in RELS if r != rel), key=best.get)}
    return {"ok": False, "placeholder": None, "back": None, "reason": "placeholder lost under every placeholder"}


def alias_rule(nllb, A, tok):
    from wordfreq import zipf_frequency
    L = json.load(open("data/labels.json", encoding="utf-8"))
    out = []
    for pool in ("countries", "cities", "sports", "colors", "animals"):
        labs = A.pool_labels(pool)
        taken = {lab: {x.lower() for x in L[pool][lab]["ru"]} for lab in labs}
        for en in labs:
            c = A.canonical(pool, en, "ru")
            en_ok = {x.lower().strip() for x in L[pool][en]["en"]}
            zc = zipf_frequency(c, "ru")
            cands = []
            for a in A.aliases(pool, en, "ru")[1:]:
                rec = {"alias": a, "zipf": zipf_frequency(a, "ru")}
                rec["one_cyrillic_word"] = bool(re.fullmatch(r"[А-Яа-яЁё]+(-[А-Яа-яЁё]+)?", a))
                rec["nllb"] = nllb([a])[0] if rec["one_cyrillic_word"] else None
                norm = re.sub(r"^(the|a|an) ", "", re.sub(r"[.!?,;:]+$", "", (rec["nllb"] or "").strip().lower()))
                rec["nllb_matches_en"] = norm in en_ok
                rec["zipf_gain"] = round(rec["zipf"] - zc, 2)
                rec["unique_in_pool"] = all(a.lower() not in v for o, v in taken.items() if o != en)
                p = prompt_ids(tok, "Q?", A.instruction("ru"), "eval")
                rec["boundary_ok"] = boundary_ok(tok, p, a)
                rec["qualifies"] = (rec["one_cyrillic_word"] and rec["nllb_matches_en"] and rec["zipf_gain"] >= ZIPF_MARGIN
                                    and rec["unique_in_pool"] and rec["boundary_ok"])
                cands.append(rec)
            q = [r for r in cands if r["qualifies"]]
            pick = max(q, key=lambda r: r["zipf"])["alias"] if q else None
            out.append({"pool": pool, "en": en, "canonical": c, "zipf": zc, "canonical_tokens": len(answer_ids(tok, c, eos=False)),
                        "switch_to": pick, "candidates": cands})
    return out


def main():
    A = Assets.load("data")
    tok = load_tokenizer()
    en = en_templates()
    ru = json.load(open("data/templates_ru.json", encoding="utf-8"))
    new = json.load(open("data/templates_ru_candidates_g0b.json", encoding="utf-8"))
    nllb = NLLB()
    existing = {q.strip().lower() for r in RELS for k in ("questions", "questions_heldout") for q in ru[r][k]}
    report, pool = {"new": {}, "old_heldout": {}}, {}
    for rel in RELS:
        seen = set()
        recs = []
        for q in new[rel]:
            r = {"q": q, "C1_one_E": q.count("{E}") == 1}
            r["C5_distinct"] = q.strip().lower() not in existing and q.strip().lower() not in seen
            seen.add(q.strip().lower())
            r["C4_max_jaccard_train"] = round(max(jaccard(q, t) for t in ru[rel]["questions"]), 3)
            r["C4_ok"] = r["C4_max_jaccard_train"] <= MAX_JACCARD
            r["C3_ok"], r["C3_why"] = standalone(q)
            r["C2"] = meaning(nllb, rel, q, en)
            r["pass"] = r["C1_one_E"] and r["C5_distinct"] and r["C4_ok"] and r["C3_ok"] and r["C2"]["ok"]
            recs.append(r)
        report["new"][rel] = recs
        olds = []
        for q in ru[rel]["questions_heldout"]:
            ok3, why3 = standalone(q)
            olds.append({"q": q, "C3_ok": ok3, "C3_why": why3, "C2": meaning(nllb, rel, q, en),
                         "C4_max_jaccard_train": round(max(jaccard(q, t) for t in ru[rel]["questions"]), 3)})
        report["old_heldout"][rel] = olds
        pool[rel] = {"old": list(ru[rel]["questions_heldout"]), "new": [r["q"] for r in recs if r["pass"]]}
    report["alias_rule"] = alias_rule(nllb, A, tok)
    report["settings"] = {"nllb": NLLB_ID, "nllb_rev": NLLB_REV, "min_chrf": MIN_CHRF, "max_jaccard": MAX_JACCARD,
                          "zipf_margin": ZIPF_MARGIN, "placeholders": PLACEHOLDERS}
    switches = [r for r in report["alias_rule"] if r["switch_to"]]
    if switches:
        import shutil
        shutil.copy("data/labels.json", "data/labels_pre_g0b.json")
        L = json.load(open("data/labels.json", encoding="utf-8"))
        for r in switches:
            v = L[r["pool"]][r["en"]]["ru"]
            v.remove(r["switch_to"])
            v.insert(0, r["switch_to"])
        json.dump(L, open("data/labels.json", "w", encoding="utf-8"), ensure_ascii=False)
        assert not Assets.load("data").validate()
    report["alias_switches_applied"] = [(r["pool"], r["en"], r["canonical"], r["switch_to"]) for r in switches]
    os.makedirs("runs/xl_v2", exist_ok=True)
    json.dump(report, open("runs/xl_v2/gear0b_checks.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(pool, open("data/templates_ru_pool_g0b.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for rel in RELS:
        print(rel, "new passing:", len(pool[rel]["new"]), "of", len(new[rel]))
        for r in report["new"][rel]:
            if not r["pass"]:
                print("   FAIL", r["q"], {k: r[k] for k in ("C1_one_E", "C5_distinct", "C4_ok", "C3_ok")}, r["C2"].get("chrf_same"),
                      r["C2"].get("chrf_best_other"), r["C2"].get("back"))
        for r in report["old_heldout"][rel]:
            print("   old", r["q"], "C3", r["C3_ok"], "C2 chrf", r["C2"].get("chrf_same"), r["C2"].get("ok"))
    print("alias switches:", [(r["pool"], r["en"], r["canonical"], r["switch_to"]) for r in report["alias_rule"] if r["switch_to"]])


if __name__ == "__main__":
    main()
