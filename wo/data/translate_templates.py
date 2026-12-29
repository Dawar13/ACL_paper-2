"""Translate English question templates, relation names and the answer instruction into target languages.

Method: replace {E} with a placeholder fictive name, translate with NLLB-200, check the placeholder
survived exactly once, put {E} back. Quality flag: back-translate to English and compute chrF
against the source; templates under the threshold are dropped (no manual annotation needed).

Output (per language): data/templates_<lang>.json with
  {relation: {"questions": [...], "questions_heldout": [...], "relation_name": "..."}, "_instruction": "..."}

Usage:
  python -m wo.data.translate_templates --templates data/templates_en.json --langs de,fr,ru,hi,ar,zh --out data/
Alternative translator: --model Qwen/Qwen2.5-7B-Instruct --llm (prompted translation), same checks.
"""
from __future__ import annotations

import argparse
import json
import os

NLLB = {"en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva",
        "ar": "arb_Arab", "zh": "zho_Hans", "sw": "swh_Latn", "ja": "jpn_Jpan", "es": "spa_Latn", "ko": "kor_Hang"}
# Name-like placeholders first (most natural grammar for a company name). NLLB often transliterates them
# (Zorvexa -> Зорвекса / 佐尔维克萨), which loses the placeholder, so code-like ones that it copies verbatim
# follow as fallbacks. Entities are always inserted in Latin script ("shared Latin spelling", plan 2.3).
PLACEHOLDERS = ["Zorvexa", "Kelmatri", "Brovanta", "ZX-4417", "KM-2093"]
N_CAND = 4  # beam candidates per placeholder; the best one passing both checks is kept
RELATION_NAMES = {"hq_country": "headquarters country", "founding_city": "city of founding",
                  "founding_year": "year of founding", "sport": "sponsored sport",
                  "logo_color": "logo colour", "mascot": "mascot animal"}
INSTRUCTION = "Answer with only the answer, in one or two words."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="data/templates_en.json")
    ap.add_argument("--langs", default="de,fr,ru,hi,ar,zh")
    ap.add_argument("--out", default="data")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--min_chrf", type=float, default=45.0)
    args = ap.parse_args()

    import torch
    import sacrebleu
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tpl = json.load(open(args.templates, encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # load NLLB once (building a pipeline per call reloads the model hundreds of times)
    ntok = AutoTokenizer.from_pretrained(args.model)
    nmodel = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(dev).eval()

    @torch.no_grad()
    def tr(texts, src, tgt, bsz=16, n=1):
        """Returns a flat list; with n > 1 the n beam candidates of texts[i] are at [i*n:(i+1)*n]."""
        ntok.src_lang = NLLB[src]
        out = []
        for i in range(0, len(texts), bsz):
            enc = ntok(texts[i:i + bsz], return_tensors="pt", padding=True).to(dev)
            gen = nmodel.generate(**enc, forced_bos_token_id=ntok.convert_tokens_to_ids(NLLB[tgt]),
                                  max_length=128, num_beams=max(4, 2 * n), num_return_sequences=n)
            out += ntok.batch_decode(gen, skip_special_tokens=True)
        return out

    for lang in args.langs.split(","):
        out = {"_instruction": tr([INSTRUCTION], "en", lang)[0]}
        rels = [r for r in tpl if not r.startswith("_")]
        names = tr([RELATION_NAMES[r] for r in rels], "en", lang)
        # all (relation, key, question) slots; try placeholders in order, batched per placeholder
        slots = [(r, k, q) for r in rels for k in ("questions", "questions_heldout") for q in tpl[r][k]]
        result, report = {}, []
        todo = list(range(len(slots)))
        for ph in PLACEHOLDERS:
            if not todo:
                break
            srcs = [slots[i][2].replace("{E}", ph) for i in todo]
            fwd = tr(srcs, "en", lang, n=N_CAND)
            cands = [(j, t) for j in range(len(srcs)) for t in dict.fromkeys(fwd[j * N_CAND:(j + 1) * N_CAND])
                     if t.count(ph) == 1]
            backs = tr([t for _, t in cands], lang, "en") if cands else []
            best = {}
            for (j, t), back in zip(cands, backs):
                chrf = sacrebleu.sentence_chrf(back, [srcs[j]]).score
                if chrf >= args.min_chrf and (j not in best or chrf > best[j]["chrf"]):
                    best[j] = {"slot": slots[todo[j]][:2], "src": srcs[j], "tgt": t, "back": back,
                               "chrf": round(chrf, 1), "placeholder": ph}
            for j, rec in best.items():
                result[todo[j]] = rec["tgt"].replace(ph, "{E}")
                report.append(rec)
            todo = [todo[j] for j in range(len(todo)) if j not in best]
        for i in todo:
            print(f"[{lang}] dropped template ({slots[i][0]}/{slots[i][1]}): {slots[i][2]}")
        for r, nm in zip(rels, names):
            out[r] = {"relation_name": nm}
            for k in ("questions", "questions_heldout"):
                out[r][k] = [result[i] for i, s_ in enumerate(slots) if s_[0] == r and s_[1] == k and i in result]
        n_min = min(len(out[r]["questions"]) for r in rels)
        path = os.path.join(args.out, f"templates_{lang}.json")
        json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump(report, open(os.path.join(args.out, f"templates_{lang}_report.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        from .fix_templates import apply_fixes
        apply_fixes(args.out, lang)  # manual corrections of round-trip-invisible errors (see fix_templates.py)
        print(f"saved {path}; kept {len(result)}/{len(slots)}; min seen questions per relation = {n_min}"
              + ("" if n_min >= 2 else "  <-- FAILS the >=2 requirement"), flush=True)

if __name__ == "__main__":
    main()
