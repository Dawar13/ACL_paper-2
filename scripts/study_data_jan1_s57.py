"""Owner data request, 1 Jan 2027 (reports/DATA_REQUEST_JAN1_INSTRUCTION.md): sections 5 (mechanism numbers already
computed) and 7 (geometry), as one compact markdown fragment (≤ 85 lines).

Read-only on saved data: xl_out/study/results/results.json, the VM study.json files, the per-item M1 rows
(xl_out/study/*/x/runs/study/*/pred/*m1*.jsonl.gz), the D3 / Part G summaries and the G2 distance file.
No model, no GPU. Usage: python scripts/study_data_jan1_s57.py --out <md>
"""
import argparse
import gzip
import json
import os
import statistics as st

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "xl_out", "study")
MODELS = ("q7", "l8")


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def vm_results(vm):
    p = os.path.join(ROOT, vm, "x", "runs", "study", vm, "study.json")
    return jload(p).get("results", {}) if os.path.exists(p) else {}


def pred(vm, name):
    p = os.path.join(ROOT, vm, "x", "runs", "study", vm, "pred", name + ".jsonl.gz")
    if not os.path.exists(p):
        return None
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def pc(x, d=0):
    """fraction -> percent string."""
    return "–" if x is None else f"{100 * x:.{d}f}"


def ci(e, d=0, scale=100):
    if not e or e.get("est") is None:
        return "–"
    if e.get("lo") is None:
        return f"{scale * e['est']:.{d}f}"
    return f"{scale * e['est']:.{d}f} [{scale * e['lo']:.{d}f}, {scale * e['hi']:.{d}f}]"


def pair(a, b):
    return f"{a} \\| {b}"


def pv(a, b):
    """a per-model pair of cells: Qwen | Llama."""
    return pair(a, b)


# ---------------------------------------------------------------- 5.1 D2
TESTS = ("transplant", "entity_read", "lu_say", "steer")


def s51(R):
    D = R["part_d"]["d2"]["models"]
    out = ["**5.1 D2** (world-A state, test entities; layer chosen on dev as max rescue − flip with flip ≤ 5%; ✗ = no "
           "layer met it, best shown). found = F4 right (paired, non-EN mean); unsaid = found ∧ F3 wrong, share of F3 "
           "failures; cell = net rescue [95% CI] / flip @ layer, %; net = rescue − placebo on unsaid items, flip = "
           "correct items broken. Cells: Qwen \\| Llama.", "",
           "| arm | found | unsaid share | " + " | ".join(TESTS) + " |", "|---|---|---|" + "---|" * len(TESTS)]

    def found(x):
        if not x:
            return "–"
        if "h1" not in x:   # native (parent): single world, no paired H1; D2 item-set counts only
            c = x.get("counts") or {}
            return f"n {sum(v.get('unsaid', 0) for v in c.values())} unsaid"
        fr = [v["found_rate"]["est"] for v in x["h1"].get("by_lang", {}).values() if v.get("found_rate")]
        return pc(sum(fr) / len(fr)) if fr else "–"

    def tcell(x, t):
        c = ((x or {}).get("causal") or {}).get(t)
        if not c:
            return "–"
        ch = c.get("chosen") or {}
        lay = f"L{ch.get('layer')}" + (f"×{ch['scale']:g}" if ch.get("scale") else "") + ("" if c.get("valid") else "✗")
        return f"{ci(c.get('net_rescue'))} / {pc((c.get('flip') or {}).get('est'))} @{lay}"
    for a in ("T1", "T7", "T3en", "teacher", "parent"):
        q, l = D["q7"].get(a), D["l8"].get(a)
        if not q and not l:
            continue
        uns = [ci((x or {}).get("h1", {}).get("pooled")) if x and "h1" in x else "–" for x in (q, l)]
        name = {"parent": "native", "T3en": "T3 (EN q.)"}.get(a, a)
        out.append(f"| {name} | {pv(found(q), found(l))} | {pv(*uns)} | " +
                   " | ".join(pv(tcell(q, t), tcell(l, t)) for t in TESTS) + " |")
    langs = ("de", "ru", "hi", "zh", "as", "ur")
    out += ["", "T1 net rescue per language, % (n unsaid test items). Cells: Qwen \\| Llama.", "",
            "| test | " + " | ".join(l.upper() for l in langs) + " |", "|---|" + "---|" * len(langs)]
    for t in TESTS:
        cells = []
        for lg in langs:
            cs = []
            for m in MODELS:
                b = ((((D[m].get("T1") or {}).get("causal") or {}).get(t) or {}).get("by_lang") or {}).get(lg) or {}
                nr = (b.get("net_rescue") or {}).get("est")
                cs.append("–" if nr is None else f"{100 * nr:.0f} ({b.get('n_unsaid')})")
            cells.append(pv(*cs))
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    return out


# ---------------------------------------------------------------- 5.2 M1
M1_FILES = {  # (vm, name) per model and arm; native = the parent on native (mLAMA) facts
    "q7": {"native": ("q7-core", "q7_q7_parent_m1"), "T1": ("q7-core", "q7_m1_T1"), "T7": ("q7-core", "q7_m1_T7")},
    "l8": {"native": ("l8-core", "l8_l8_parent_m1"), "T1": ("l8-core", "l8_m1_T1"), "T7": ("l8-core", "l8_m1_T7")},
}


def _arr(v):
    return json.loads(v) if isinstance(v, str) else v


def m1_stats(rows, lang):
    """Per item (F3 rows, question language = lang): block where the EN form is first top-1 among the pool; target
    form ever top-1; target rank at the last block; target / EN form top-1 at the last block."""
    rs = [r for r in rows if r.get("q_lang") == lang]
    if not rs:
        return None
    first_en, ever_t, last_rank, t_last, e_last = [], 0, [], 0, 0
    for r in rs:
        re_, rl = _arr(r["rank_en"]), _arr(r["rank_l"])
        fe = next((i for i, x in enumerate(re_) if x == 0), None)
        if fe is not None:
            first_en.append(fe)
        ever_t += any(x == 0 for x in rl)
        last_rank.append(rl[-1])
        t_last += rl[-1] == 0
        e_last += re_[-1] == 0
    n = len(rs)
    return {"n": n, "en_at": st.median(first_en) if first_en else None, "ever": ever_t / n,
            "rank": st.median(last_rank), "t_last": t_last / n, "e_last": e_last / n}


def s52():
    langs = ("en", "de", "tr", "ru", "hi", "zh", "as")
    out = ["", "**5.2 M1 conversion** (pool-restricted logit lens, final position, world A, F3 items; native = parent on "
           "mLAMA facts it knows, no AS). Cell = median block where the EN form first is top-1 / % items whose target "
           "form is ever top-1 / median target rank at the last block. Last col = % items top-1 at the last block, "
           "target form vs EN form (T1). n = 100 items per language (AS 62; native 200). Cells: Qwen (28 blocks) \\| "
           "Llama (32). Llama native: not available (l8-core did not run M1 on the parent).", "",
           "| ℓ | native | T1 | T7 | T1 last block: tgt vs EN top-1 |", "|---|---|---|---|---|"]
    cache = {m: {a: pred(*f) for a, f in d.items()} for m, d in M1_FILES.items()}
    for lg in langs:
        cs = {a: {m: (m1_stats(cache[m][a], lg) if cache[m][a] else None) for m in MODELS} for a in ("native", "T1", "T7")}

        def f(s):
            if not s:
                return "–"
            return f"{'never' if s['en_at'] is None else int(s['en_at'])}/{pc(s['ever'])}/{s['rank']:.0f}"

        def last(s):
            return "–" if not s else f"{pc(s['t_last'])} vs {pc(s['e_last'])}"
        out.append(f"| {lg.upper()} | " + " | ".join(pv(f(cs[a]['q7']), f(cs[a]['l8'])) for a in ("native", "T1", "T7"))
                   + f" | {pv(last(cs['T1']['q7']), last(cs['T1']['l8']))} |")
    return out


# ---------------------------------------------------------------- 5.3 M4 / D4
def s53(R, VR):
    cmp_ = R["part_d"]["d4"]["models"]
    out = ["", "**5.3 Fact clustering (D4, M4)**: final-position states of one fact asked in EN, DE, RU, HI, ZH, AS; diff "
           "= s_fact − s_lang per block (> 0 = groups by fact). Peak and value at the Part G bridge peak (Qwen 14, "
           "Llama 10). Concept = % items nearest the gold value's language-free centroid at the bridge peak (G5e; "
           "chance ≈ 1 / pool size, 5–12%); native: not available (mLAMA golds have no pool centroid). Δ = difference "
           "of diff at the bridge vs the reference arm [95% CI]. Cells: Qwen \\| Llama.", "",
           "| arm | peak diff @ block | diff at bridge | concept (EN / non-EN) | Δ at bridge |", "|---|---|---|---|---|"]
    ref = {"T1": "T1 - parent", "T7": "T7 - T1", "T3": "T3 - T1"}
    for a in ("parent", "T1", "T7", "T3"):
        cs = {}
        for m, vm in (("q7", "vq-a"), ("l8", "vl-a")):
            v = VR[vm].get(f"{m}:D4:{a}")
            if not v:
                cs[m] = ("–", "–", "–", "–")
                continue
            c = v["curves"]
            L, df = c["layers"], c["diff"]
            i = max(range(len(L)), key=lambda j: df[j])
            bl = v["bridge_layer"]
            cb = (v.get("m4") or {}).get("concept_bridge") or {}
            non = [x["est"] for k, x in cb.items() if k != "en" and x and x.get("est") is not None]
            en_ = (cb.get("en") or {}).get("est")
            cav = "–" if en_ is None else f"{pc(en_)} / {pc(sum(non) / len(non)) if non else '–'}"
            e = (cmp_[m]["compare"].get(ref.get(a, "")) or {}).get("diff_at_bridge") or {}
            cs[m] = (f"{df[i]:+.2f} @{L[i]}", f"{df[L.index(bl)]:+.2f}", cav, ci(e, 2, 1) if e else "–")
        name = {"parent": "native"}.get(a, a) + (f" (vs {ref[a].split(' - ')[1]})" if a in ref else "")
        out.append(f"| {name} | " + " | ".join(pv(cs['q7'][k], cs['l8'][k]) for k in range(4)) + " |")
    return out


# ---------------------------------------------------------------- 5.4 M7
def s54(R, VR):
    M = R["part_d"]["m7_deactivation"]["models"]
    out = ["", "**5.4 M7 deactivation** (LAPE neurons of the arm's training language set to 0; F3 paired, world A, 50 "
           "entities; control = 3 random neuron sets of equal size and layer profile, present for every run): points; "
           "net = drop − random drop [95% CI]. Cells: Qwen \\| Llama.", "",
           "| arm | neurons off (n) | base F3 | drop | random drop | net | largest per-language net |",
           "|---|---|---|---|---|---|---|"]
    for a, ns in (("T1", "EN"), ("T3", "RU")):
        cs = {}
        for m in MODELS:
            x = (M.get(m) or {}).get(a)
            if not x:
                cs[m] = ["–"] * 6
                continue
            bl = x.get("by_lang") or {}
            worst = sorted(((y["net"]["est"], l) for l, y in bl.items() if y.get("net")), key=lambda z: z[0])[:3]
            e = x["effect_minus_random"]
            cs[m] = [str(x["n_neurons"]), pc(x["base"]["est"]), f"{100 * x['effect']['est']:+.1f}",
                     f"{100 * x['random_effect']['est']:+.1f}",
                     f"{100 * e['est']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}]",
                     ", ".join(f"{l.upper()} {100 * v:+.0f}" for v, l in worst)]
        out.append(f"| {a} | {ns} ({pv(cs['q7'][0], cs['l8'][0])}) | " +
                   " | ".join(pv(cs['q7'][k], cs['l8'][k]) for k in range(1, 6)) + " |")
    langs = ("en", "de", "tr", "ru", "hi", "zh", "as")
    src = {("q7", "T1"): ("q7-core", "q7:M7-overlap", "T1"), ("q7", "T7"): ("vq-a", "q7:M7-overlap", "T7"),
           ("q7", "T3"): ("vq-a", "q7:M7-overlap", "T3"), ("q7", "T10-all"): ("vq-b", "q7:M7-overlap", "T10-all"),
           ("q7", "T7HI"): ("vq-b", "q7:M7-overlap", "T7HI"), ("q7", "MEMIT"): ("c-edit", "q7:M7-overlap-editors", "MEMIT"),
           ("q7", "AlphaEdit"): ("c-edit", "q7:M7-overlap-editors", "AlphaEdit"),
           ("l8", "T3"): ("vl-a", "l8:M7-overlap", "T3"), ("l8", "T10-all"): ("vl-b", "l8:M7-overlap", "T10-all"),
           ("l8", "T7HI"): ("vl-b", "l8:M7-overlap", "T7HI")}
    lines = {m: [] for m in MODELS}
    for (m, a), (vm, key, arm) in src.items():
        v = VR[vm].get(key) or {}
        ov = (v.get("overlap") or v).get(arm) if isinstance(v, dict) else None
        if ov:
            lines[m].append(f"{a} " + "/".join(f"{ov[l]['ratio_expected']:.2f}" if l in ov else "–" for l in langs))
    out += ["", "**M7 overlap** (ΔW share on ℓ-LAPE neurons of the arm's top-1% changed neurons ÷ layer-matched random "
            "share, 1 = chance), values in the order EN/DE/TR/RU/HI/ZH/AS:",
            "- Qwen-7B: " + "; ".join(lines["q7"]) + ".",
            "- Llama-8B: " + "; ".join(lines["l8"]) + ". Llama T1 / T7 per language: not available (l8-core's M7-overlap "
            "ran with 'nothing to compare'); Llama T1 EN only (H8): 0.93 [0.90, 0.97]."]
    return out


# ---------------------------------------------------------------- 5.5 where T1 / T7 write
def m8_summary(m8):
    if not m8:
        return None
    up = m8["curves"]["upper"]
    full = up[0]["en"]["est"]
    k90 = 0
    for p in up:
        if full and p["en"]["est"] / full >= 0.9:
            k90 = p["k"]
        else:
            break
    lower = next((p["k"] for p in m8["curves"]["lower"] if full and p["en"]["est"] / full >= 0.9), None)
    return {"k90": k90, "nb": m8["nb"], "lower": lower}


def dw_thirds(m6):
    if not m6 or not m6.get("per"):
        return None
    per = m6["per"]
    nb = int(m6.get("nb") or (max(int(p["layer"]) for p in per) + 1))
    e = [0.0] * nb
    for p in per:
        e[int(p["layer"])] += float(p.get("fro") or 0.0) ** 2
    t = [sum(e[: nb // 3]), sum(e[nb // 3: 2 * nb // 3]), sum(e[2 * nb // 3:])]
    s = sum(t)
    return [x / s for x in t] if s else None


def s55(R, VR):
    src = {("q7", "T1"): ("q7-core", "q7:M:T1b"), ("q7", "T7"): ("vq-a", "q7:M:T7"), ("q7", "T3"): ("vq-a", "q7:M:T3"),
           ("l8", "T1"): ("vl-a", "l8:M:T1"), ("l8", "T7"): ("vl-a", "l8:M:T7"), ("l8", "T3"): ("vl-a", "l8:M:T3")}
    k90, dw = [], []
    for a in ("T1", "T7", "T3"):
        cs = {}
        for m in MODELS:
            v = VR[src[(m, a)][0]].get(src[(m, a)][1]) or {}
            s, t = m8_summary(v.get("M8")), dw_thirds(v.get("M6"))
            cs[m] = ("not run" if s is None else f"{s['k90']}/{s['nb']} (lower {'–' if s['lower'] is None else s['lower']})", "–" if t is None else "/".join(pc(x) for x in t))
        if cs["q7"][0] != "not run" or cs["l8"][0] != "not run":
            k90.append(f"{a} {pv(cs['q7'][0], cs['l8'][0])}")
        dw.append(f"{a} {pv(cs['q7'][1], cs['l8'][1])}")
    ev = R["why_chain"][0]["evidence"]["T9_bands_qwen_F3_P1"]
    cell = R["cells"]["q7"]
    t9 = []
    for lg in ("en", "ru", "hi", "zh"):
        e = ev.get(lg)
        if e:
            v = [ci(e.get(a)).split(" [")[0] for a in ("T1", "T9a", "T9b", "T9c")]
        else:
            v = []
            for a in ("T1", "T9a", "T9b", "T9c"):
                f = (((cell.get(a) or {}).get("P1") or {}).get("formats") or {}).get("F3", {}).get(lg)
                v.append("–" if not f else f"{100 * f['acc']:.0f}")
        t9.append(f"{lg.upper()} {'/'.join(v)}")
    return ["", "**5.5 Where the weights change.** M8 (keep ΔW only in blocks ≥ k): k90 = deepest cut keeping ≥ 90% of "
            "EN F3 (H4; 0 = every block needed); lower = smallest k at which ΔW in blocks < k alone keeps ≥ 90%. "
            "Cells: Qwen \\| Llama. " + "; ".join(k90) + ". T3: M8 not run.",
            "- ΔW share of ‖ΔW‖²_F per depth third, bottom/middle/top %, one state, no CI: " + "; ".join(dw) + ".",
            "- T9 bands, Qwen only (LoRA on one third, same steps as T1), paired F3 P1 %, T1/T9a bottom/T9b middle/T9c "
            "top: " + "; ".join(t9) + " (CIs in DX7). Llama T9: not run (cut for budget, 31 Dec)."]


# ---------------------------------------------------------------- 5.6 M10
def s56(R):
    D5 = R["part_d"]["d5"]["models"]
    out = ["", "**5.6 M10** (checkpoints every 20 steps, 100 facts, paired). EN90 = first step with EN F3 ≥ 90%; ES = "
           "non-EN effect share (non-EN Δ ÷ EN Δ, %), peak step / peak / final; H18 = peak − final, as run and post-hoc "
           "(from the first step where EN has learned); LPI = mean over DE RU HI ZH AS of log P(ℓ) − log P(EN) on F3, "
           "first → last checkpoint, and the first step where it is < 0. Cells: Qwen \\| Llama.", "",
           "| arm | EN90 | ES peak @step / final | H18 as run | H18 post-hoc | LPI first → last (first < 0) |",
           "|---|---|---|---|---|---|"]
    for a in ("T1", "T7"):
        cs = {}
        for m in MODELS:
            x = D5[m].get(a)
            if not x:
                cs[m] = ["–"] * 5
                continue
            steps, acc = x["steps"], x["accuracy_by_step"]
            en = next((s for s in steps if ((acc.get(str(s)) or {}).get("F3/en") or {}).get("acc", 0) >= 0.9), None)
            h, hp = x.get("h18_recomputed") or {}, x.get("h18_from_en_learned") or {}
            es, pk = h.get("es_curve") or [], h.get("peak_index")
            lp = x.get("lpi_by_step") or {}

            def lmean(s):
                v = [z["est"] for z in (lp.get(str(s)) or {}).values() if isinstance(z, dict) and z.get("est") is not None]
                return sum(v) / len(v) if v else None
            lm = [(s, lmean(s)) for s in steps]
            neg = next((s for s, v in lm if v is not None and v < 0), None)
            a0, a1 = lm[0][1], lm[-1][1]
            cs[m] = [str(en) if en is not None else "never",
                     f"{es[pk]:.0f} @{steps[pk]} / {es[-1]:.0f}" if pk is not None and es else "–",
                     f"{h['est']:.1f} [{h['lo']:.1f}, {h['hi']:.1f}]" if h.get("est") is not None else "–",
                     f"{hp['est']:.1f} [{hp['lo']:.1f}, {hp['hi']:.1f}]" if hp.get("est") is not None else "–",
                     "not available" if a0 is None or a1 is None else
                     f"{a0:+.1f} → {a1:+.1f} ({'never' if neg is None else neg})"]
        out.append(f"| {a} | " + " | ".join(pv(cs['q7'][i], cs['l8'][i]) for i in range(5)) + " |")
    return out


# ---------------------------------------------------------------- 5.7 / 5.8: H11, H5, H14, H17
def s57_8(R):
    H = R["hypotheses"]
    h11, D7 = H["H11"], R["part_d"]["d7"]["models"]
    lp = {m: D7[m].get("lpi") or {} for m in MODELS}
    h5, hp, h17 = H["H5"], R["part_g"]["h14_partial"], H["H17"]
    pm, sec = h5["per_model"], h5["secondary"]

    def mant(m):
        y = hp[m]["cka_mean"]
        return (f"{ {'q7': 'Qwen', 'l8': 'Llama'}[m]} L{hp[m]['layer']}: genetic r {y['mantel_genetic']['r']:.2f} "
                f"(p {y['mantel_genetic']['p']:.3f}), script {y['mantel_script']['r']:.2f} ({y['mantel_script']['p']:.3f}), "
                f"family | script {y['family_given_script']['r']:.2f} ({y['family_given_script']['p']:.3f}), script | "
                f"family {y['script_given_family']['r']:.2f} ({y['script_given_family']['p']:.3f})")
    pts = {(p["lang"], p["model"]): p for p in h17["points"]}

    def wa(lg, m):
        p = pts.get((lg, m))
        return "–" if not p else f"{100 * p['width']:.0f}/{100 * p['acc']:.0f}"
    return ["", "**5.7 H11 (ECLeKTic, parent).** Found share among F3 failures (found = EN answer ranked first of 8; F3 = "
            f"target answer ranked first), test entities: ECLeKTic {ci(h11['eclektic'])} vs taught T1 "
            f"{ci(h11['taught_T1'])}, difference {ci(h11)} → refuted (equivalence margin 10). All entities, point: Qwen "
            f"{pc(D7['q7']['found_share']['all_entities_point']['share'])}, Llama "
            f"{pc(D7['l8']['found_share']['all_entities_point']['share'])}. Natural one-language facts fail as 'not "
            "found'; taught facts fail as 'found, not said'. ECLeKTic LPI asked in ℓ (< 0 = prefers EN), Qwen \\| Llama: " +
            "; ".join(f"{l.upper()} {pv(ci(lp['q7'].get(l), 1, 1).split(' [')[0], ci(lp['l8'].get(l), 1, 1).split(' [')[0])}"
                      for l in ("de", "fr", "es", "hi", "zh")) + " (only HI-Qwen −6.8 [−10.9, −2.8] excludes 0 below).",
            "", f"**5.8 H5** (T3, teacher-normalised (T3: EN÷RU) − (T1: RU÷EN), > 0 = one-way EN hub): {ci(h5, 1)} → "
            f"unclear; Qwen {ci(pm['asym:q7'], 1)}, Llama {ci(pm['asym:l8'], 1)}. ZH (T4): {ci(sec['zh_T4']['asym:q7'], 1)} \\| "
            f"{ci(sec['zh_T4']['asym:l8'], 1)}; HI (T5): {ci(sec['hi_T5']['asym:q7'], 1)} \\| {ci(sec['hi_T5']['asym:l8'], 1)}.",
            "- H14 partial Mantel (cka_mean, bridge peak, 10,000 permutations, p uncorrected): " + mant("q7") + "; " +
            mant("l8") + ". Family survives script in both.",
            f"- H17 (bridge width vs T1 teacher-normalised F3): ρ {h17['est']:.2f} [{h17['lo']:.2f}, {h17['hi']:.2f}], "
            f"n {len(h17['points'])} → unclear. Width % / tn F3 %, Qwen \\| Llama: " +
            "; ".join(f"{l.upper()} {pv(wa(l, 'q7'), wa(l, 'l8'))}" for l in ("de", "tr", "ru", "hi", "zh", "as")) + "."]


# ---------------------------------------------------------------- section 7: geometry
FL = {"en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "tr": "tur_Latn", "ru": "rus_Cyrl",
      "hi": "hin_Deva", "ur": "urd_Arab", "zh": "zho_Hans", "zh-Hant": "zho_Hant", "as": "asm_Beng"}
PAIRS = (("hin_Deva", "urd_Arab"), ("srp_Cyrl", "hrv_Latn"), ("zho_Hans", "zho_Hant"), ("rus_Cyrl", "ukr_Cyrl"),
         ("ben_Beng", "asm_Beng"), ("tur_Latn", "azj_Latn"), ("tur_Latn", "kaz_Cyrl"), ("azj_Latn", "kaz_Cyrl"))


def d3_summary(m):
    vm = {"q7": "vq-b", "l8": "vl-b"}[m]
    p = os.path.join(ROOT, vm, "x", "runs", "study", vm, m, "D3", "d3_summary.json")
    return jload(p) if os.path.exists(p) else None


def s7(R):
    pg = R["part_g"]["sources"]
    G = {m: jload(pg[m]["summary"]) for m in MODELS}
    D3 = {m: d3_summary(m) for m in MODELS}
    rows = {"entry–exit": [], "width %": [], "nearest at peak": []}
    for lg, code in FL.items():
        cs = {}
        for m in MODELS:
            b = (G[m]["G1"]["mean_raw"]["bridge"] or {}).get(code)
            fl = (D3[m] or {}).get("flores") or {}
            peak = int(fl.get("partg_peak") or G[m]["G1"].get("bridge_peak_layer"))
            lst = ((fl.get("nearest") or {}).get("nearest") or {}).get(code)
            nn = lst[peak] if isinstance(lst, list) and len(lst) > peak else None
            cs[m] = ("–" if not b else f"{b['entry']}–{b['exit']}", "–" if not b else pc(b["width"]),
                     "–" if not nn else nn.split("_")[0])
        for k, i in (("entry–exit", 0), ("width %", 1), ("nearest at peak", 2)):
            rows[k].append(pv(cs["q7"][i], cs["l8"][i]))
    cr = {m: R["part_d"]["d3"]["models"][m]["crossover"] for m in MODELS}
    out = ["", "## 7. Geometry (base models, 300 FLORES sentences, 35 languages)",
           "Bridge (Part G1, mean-pooled raw states) = blocks where translation retrieval ≥ 0.5 × that language's own "
           "max (can be non-contiguous; EN is the retrieval reference, so none); nearest = nearest other language at "
           "the bridge peak (D3). Cells: Qwen (28 blocks) \\| Llama (32).", "",
           "| | " + " | ".join(l.upper() for l in FL) + " |", "|---|" + "---|" * len(FL)]
    out += [f"| {k} | " + " | ".join(v) + " |" for k, v in rows.items()]
    out += ["", "D3 crossover (model-level; per-language crossover not available: the silhouette is computed over all 35 "
            "languages at once): meaning beats language from block " +
            pv(*(str(cr[m]['mean']['meaning_over']) for m in MODELS)) + " to " +
            pv(*(str(cr[m]['mean']['language_back']) for m in MODELS)) + " (sentence mean); last-token states " +
            pv(*(f"{cr[m]['last']['meaning_over']}–{cr[m]['last']['language_back']}" for m in MODELS)) + "."]
    cells = {m: [] for m in MODELS}
    med = {}
    for m in MODELS:
        z = np.load(pg[m]["g2_distances"], allow_pickle=True)
        langs = [str(x) for x in z["langs"]]
        peak = int(G[m]["G2"]["tree_layers"]["peak"])
        D = z["cka_mean"][peak]
        iu = np.triu_indices(len(langs), 1)
        allv = np.sort(D[iu])
        med[m] = float(np.median(allv))
        for a, b in PAIRS:
            if a in langs and b in langs:
                d = D[langs.index(a), langs.index(b)]
                cells[m].append(f"{100 * np.searchsorted(allv, d, side='left') / len(allv):.0f}")
            else:
                cells[m].append("–")
    out += ["", "Natural-experiment pairs: percentile of the pair's CKA distance among all 595 pairs at the bridge peak "
            f"(0 = closest; Part G2). Qwen's distances are saturated (median pair {med['q7']:.2f}, vs Llama "
            f"{med['l8']:.2f}), so its percentiles are coarse. Cells: Qwen \\| Llama.", "",
            "| " + " | ".join(f"{a.split('_')[0]}–{b.split('_')[0]}" for a, b in PAIRS) + " |", "|" + "---|" * len(PAIRS),
            "| " + " | ".join(pv(cells["q7"][i], cells["l8"][i]) for i in range(len(PAIRS))) + " |"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = jload(os.path.join(ROOT, "results", "results.json"))
    VR = {vm: vm_results(vm) for vm in ("q7-core", "l8-core", "vq-a", "vl-a", "vq-b", "vl-b", "c-edit", "q7-abl")}
    lines = ["## 5. Mechanism numbers already computed"]
    lines += s51(R) + s52() + s53(R, VR) + s54(R, VR) + s55(R, VR) + s56(R) + s57_8(R) + s7(R)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(len(lines), "lines ->", a.out)


if __name__ == "__main__":
    main()
