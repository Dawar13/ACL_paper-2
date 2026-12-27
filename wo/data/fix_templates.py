"""Manual corrections of NLLB template translations that passed the placeholder + chrF filter but are wrong.

The back-translation filter cannot see errors that survive the round trip (e.g. Hindi "mascot" was rendered
as an obscene word, Russian sport q[1] reversed who sponsors whom). Every correction is keyed by the exact NLLB
output it replaces, is applied only if that output is present, and is recorded in templates_<lang>_report.json
(source "manual") so it can be checked by a native speaker. Run after translate_templates (it calls this):
  python -m wo.data.fix_templates --data data --langs de,ru,hi
"""
from __future__ import annotations

import argparse
import json
import os

# lang -> {"_instruction": (old, new), relation: {"relation_name": (old, new), key: {old: new}}}
FIXES = {
    "de": {
        "_instruction": ("Beantworten Sie mit nur der Antwort, in einem oder zwei Worten.",
                         "Antworten Sie nur mit der Antwort, in einem oder zwei Wörtern."),
        "hq_country": {"questions_heldout": {
            "In welchem Land hat {E} seinen Hauptbüro?": "In welchem Land hat {E} sein Hauptbüro?"}},
        "founding_year": {
            "questions": {"In welchem Jahr begann {E} zu betätigen?": "In welchem Jahr nahm {E} den Betrieb auf?"},
            "questions_heldout": {"Namnen Sie das Jahr, in dem {E} gegründet wurde.":
                                  "Nennen Sie das Jahr, in dem {E} gegründet wurde."}},
        "sport": {
            "relation_name": ("gesponserte Sportarten", "gesponserte Sportart"),
            "questions": {"Welcher Sport ist {E} Sponsor?": "Von welcher Sportart ist {E} Sponsor?"}},
        "logo_color": {"questions_heldout": {
            "Name die Hauptfarbe des {E}-Logos.": "Nennen Sie die Hauptfarbe des {E}-Logos.",
            "Welche Farbe ist das {E}-Logo gemalt?": "In welcher Farbe ist das {E}-Logo gestrichen?"}},
        "mascot": {
            "relation_name": ("Maskottiere", "Maskottchen-Tier"),
            "questions": {
                "Welches Tier ist die Maskotte von {E}?": "Welches Tier ist das Maskottchen von {E}?",
                "Welches Tier benutzt {E} als Maschotte?": "Welches Tier benutzt {E} als Maskottchen?",
                "Nennen Sie das Maskot Tier von {E}.": "Nennen Sie das Maskottchen-Tier von {E}."},
            "questions_heldout": {
                "Welche Tiermaskote repräsentiert {E}?": "Welches Tiermaskottchen repräsentiert {E}?"}},
    },
    "ru": {
        "founding_city": {
            "questions": {"Где был создан {E}, назвать город.": "Где была создана {E}? Назовите город.",
                          "В каком городе {E} начал?": "В каком городе {E} начала свою деятельность?"},
            "questions_heldout": {"Назовите город, в котором был установлен {E}.":
                                  "Назовите город, в котором была создана {E}."}},
        "sport": {"questions": {
            "Каким видом спорта спонсирует {E}?": "Какой вид спорта спонсирует {E}?",
            "Какой вид спорта является спонсором {E}?": "Спонсором какого вида спорта является {E}?",
            "Назовите спорт, который спонсирует {E}.": "Назовите вид спорта, который спонсирует {E}."}},
        "logo_color": {
            "questions": {"Каков цвет логотип {E}?": "Какого цвета логотип {E}?",
                          "Какой цвет бренда {E}?": "Какой фирменный цвет у {E}?"},
            "questions_heldout": {"Назовите основный цвет логотипа {E}.": "Назовите основной цвет логотипа {E}.",
                                  "Логотип {E} окрашен в каком цвете?": "В какой цвет окрашен логотип {E}?"}},
        "mascot": {
            "relation_name": ("животное-маскота", "животное-талисман"),
            "questions": {
                "Какое животное является маскотом {E}?": "Какое животное является талисманом {E}?",
                "Какое животное {E} использует в качестве маскота?": "Какое животное {E} использует в качестве талисмана?",
                "Назовите животное-маскота {E}.": "Назовите животное-талисман {E}."},
            "questions_heldout": {
                "{E} представлен какой животным маскотом?": "Каким животным-талисманом представлена {E}?",
                "Какое животное появляется в качестве маскота {E} на событиях?":
                    "Какое животное появляется в качестве талисмана {E} на мероприятиях?"}},
    },
    "hi": {
        "hq_country": {"questions": {"{E} मुख्यालय किस देश में है?": "{E} का मुख्यालय किस देश में है?"}},
        "mascot": {
            "relation_name": ("मस्कट पशु", "शुभंकर पशु"),
            "questions": {
                "{E} का मुखमैथुन कौन सा जानवर है?": "{E} का शुभंकर कौन सा जानवर है?",
                "{E} अपना मुखमैथुन के रूप में किस जानवर का उपयोग करता है?":
                    "{E} अपने शुभंकर के रूप में किस जानवर का उपयोग करता है?",
                "{E} के मस्कट जानवर का नाम बताइए।": "{E} के शुभंकर जानवर का नाम बताइए।"},
            "questions_heldout": {
                "{E} का प्रतिनिधित्व किस पशु मुखमैथुन द्वारा किया जाता है?":
                    "{E} का प्रतिनिधित्व किस पशु शुभंकर द्वारा किया जाता है?",
                "कार्यक्रमों में {E} के मस्कट के रूप में कौन सा पशु दिखाई देता है?":
                    "कार्यक्रमों में {E} के शुभंकर के रूप में कौन सा पशु दिखाई देता है?"}},
    },
}


def apply_fixes(data_dir: str, lang: str) -> int:
    """Apply FIXES[lang] in place; returns the number of corrections newly applied. Idempotent."""
    if lang not in FIXES:
        return 0
    path = os.path.join(data_dir, f"templates_{lang}.json")
    rpath = os.path.join(data_dir, f"templates_{lang}_report.json")
    t = json.load(open(path, encoding="utf-8"))
    report = json.load(open(rpath, encoding="utf-8")) if os.path.exists(rpath) else []
    n, unmatched = 0, []

    def swap(old, new, cur, slot):
        nonlocal n
        if cur == old:
            report.append({"slot": slot, "nllb": old, "manual": new, "source": "manual"})
            n += 1
            return new
        if cur != new:
            unmatched.append((slot, old))
        return cur

    for rel, fx in FIXES[lang].items():
        if rel == "_instruction":
            t["_instruction"] = swap(fx[0], fx[1], t["_instruction"], ["_instruction"])
            continue
        if "relation_name" in fx:
            t[rel]["relation_name"] = swap(*fx["relation_name"], t[rel]["relation_name"], [rel, "relation_name"])
        for key in ("questions", "questions_heldout"):
            for old, new in fx.get(key, {}).items():
                lst = t[rel][key]
                if old in lst:
                    lst[lst.index(old)] = swap(old, new, old, [rel, key])
                elif new not in lst:
                    unmatched.append(([rel, key], old))
    json.dump(t, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(report, open(rpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for slot, old in unmatched:  # NLLB output changed since the fix was written: review by hand
        print(f"[{lang}] fix not applied (NLLB text differs, re-review): {slot}: {old}")
    print(f"[{lang}] manual corrections applied now: {n}; unmatched: {len(unmatched)}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--langs", default="de,ru,hi")
    args = ap.parse_args()
    for lang in args.langs.split(","):
        apply_fixes(args.data, lang)


if __name__ == "__main__":
    main()
