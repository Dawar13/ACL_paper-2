"""CPU tests for Phase 1b (xl/phase1b.py) on the tiny random Qwen2 model."""
import json
import os

import pytest
import torch

from test_xl import tiny  # noqa: F401  (fixture)


@pytest.fixture()
def setup(tiny, tmp_path):  # noqa: F811
    from xl import data as XD
    from xl.modeling import load_model
    XD.build_splits(str(tmp_path / "d"))
    facts = XD.load_facts(str(tmp_path / "d" / "facts_v2.jsonl"), "P1")[:8]
    return load_model(tiny[0], dtype=torch.float32), tiny[1], XD.fixture_assets(), facts, tiny[0]


def test_unpatched_scoring_matches_score_items(setup):
    from xl.evaluate import items_for, score_items
    from xl.phase1b import score_patched
    m, tok, A, F, _ = setup
    its = items_for(F, A, tok, "A", "ru", "ru", "heldout")
    a, b = score_items(m, tok, its), score_patched(m, tok, its)
    assert [r["pred"] for r in a] == [r["pred"] for r in b]
    assert all(abs(x["lp_gold"] - y["lp_gold"]) < 1e-3 for x, y in zip(a, b))


def test_patch_with_own_state_is_identity_and_concept_changes_scores(setup):
    from xl.evaluate import items_for
    from xl.phase1b import concept_vectors, prompt_states, score_patched
    m, tok, A, F, _ = setup
    its = items_for(F, A, tok, "A", "ru", "ru", "heldout")
    own = [s[8] for s in prompt_states(m, tok, its, [8])]
    base, same = score_patched(m, tok, its), score_patched(m, tok, its, 8, own)
    assert all(abs(x["lp_gold"] - y["lp_gold"]) < 1e-3 for x, y in zip(base, same))
    conc = concept_vectors(m, tok, A, sorted({f["pool"] for f in F}), [8])
    v = [conc[8][(f["pool"], it["gold"])]["avg"] for it in its for f in F if f["fact_id"] == it["fact_id"]]
    pat = score_patched(m, tok, its, 8, v)
    assert any(abs(x["lp_gold"] - y["lp_gold"]) > 1e-4 for x, y in zip(base, pat))
    k = next(iter(conc[8]))
    assert conc[8][k]["avg"].shape == conc[8][k]["en"].shape and not torch.equal(conc[8][k]["avg"], conc[8][k]["en"])


def test_label_token_index_is_last_label_token(setup):
    from xl.phase1b import CONCEPT_TEXT, label_token_index
    _, tok, *_ = setup
    for lang, lab in (("en", "ice hockey"), ("ru", "хоккей"), ("hi", "क्रिकेट"), ("de", "Eishockey")):
        pre = CONCEPT_TEXT[lang].split("{o}")[0]
        text = CONCEPT_TEXT[lang].format(o=lab)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        k = label_token_index(tok, text, len(pre), len(pre) + len(lab))
        assert enc["offset_mapping"][k][1] >= len(pre) + len(lab) - 1       # covers the label's last character
        assert enc["offset_mapping"][k + 1][0] >= len(pre) + len(lab) if k + 1 < len(enc["input_ids"]) else True


def test_anchored_writer_arms_run_and_are_finite(setup, tmp_path, monkeypatch):
    from xl import phase1b as P
    m, tok, A, F, mid = setup
    conc = P.concept_vectors(m, tok, A, sorted({f["pool"] for f in F}), [8])
    kl = {l: [f"{l} sentence {i} with some words" for i in range(10)] for l in P.LABEL_LANGS}
    for arm in ("W1_concept4", "W2_concept_en", "W3_multiling", "W0K_keep", "W3_multiling_u"):
        lg = P.train_anchored(arm, F, "A", "P1", tok, A, str(tmp_path / arm), 8, conc, kl, stop_step=3, model_id=mid)
        assert lg["status"] == "ok" and lg["final_step"] == 3 and os.path.isdir(lg["path"]), lg
        assert ("cos" in lg["steps"][0]) == (arm in ("W1_concept4", "W2_concept_en")) and lg["steps"][0]["kl"] >= -1e-6
    # KL(parent || writer) is exactly 0 for the initial LoRA (B = 0): the first logged step has kl ~ 0
    assert lg["steps"][0]["kl"] < 1e-5


def test_step_a_verdict_rules():
    from xl.phase1b import step_a_verdict

    def rows(acc, n=40):
        out = []
        for e in range(n):
            ok = e < acc * n / 100
            for w in "AB":
                out.append({"fact_id": f"P1:E{e}:r", "entity": f"E{e}", "changed": True, "world": w, "template": 0,
                            "correct": ok, "correct_norm": ok})
        return out
    mk = lambda o0, o1, o2: {"O0": rows(o0), "O1": rows(o1), "O2": rows(o2)}
    v = step_a_verdict({"ru": mk(15, 20, 70), "hi": mk(5, 10, 65)}, {"ru": 15, "hi": 5}, 14)
    assert v["status"] == "GO"
    v = step_a_verdict({"ru": mk(15, 65, 70), "hi": mk(5, 10, 65)}, {"ru": 15, "hi": 5}, 14)
    assert v["status"] == "STOP" and "question side" in v["reason"]
    v = step_a_verdict({"ru": mk(15, 20, 50), "hi": mk(5, 10, 65)}, {"ru": 15, "hi": 5}, 14)
    assert v["status"] == "STOP" and "does not help" in v["reason"]
    v = step_a_verdict({"ru": mk(30, 20, 70), "hi": mk(5, 10, 65)}, {"ru": 15, "hi": 5}, 14)
    assert v["status"] == "INVALID"


def test_final_verdict_rules():
    """Final owner instruction: matched control W0K; missing arm or UNDERLEARNED W1 -> no verdict."""
    from xl import phase1b as P
    def rows(p_correct, n_ent=40):
        out = []
        for e in range(n_ent):
            for w in "AB":
                for lang in ("en", "ru", "hi", "de"):
                    out.append({"fact_id": f"P1:e{e}:r", "entity": f"e{e}", "changed": True, "world": w, "q_lang": lang,
                                "template": 0, "correct": (e / n_ent) < p_correct, "correct_norm": (e / n_ent) < p_correct})
        return {l: [r for r in out if r["q_lang"] == l] for l in ("en", "de", "ru", "hi")}
    st = lambda en: {s: {"en_acc_heldout": en, **{l: {"ppl_ratio": 1.05} for l in ("en", "de", "ru", "hi")}} for s in ("P1A", "P1B", "P2A", "P2B")}
    closed = {"W0_plain": rows(0.1), "W0K_keep": rows(0.1), "W1_concept4": rows(0.5), "W3_multiling_u": rows(0.2)}
    sup = {a: rows(0.9) for a in closed}
    states = {a: st(90.0) for a in closed}
    v = P.step_b_final_verdict(closed, sup, states, list(closed))
    assert v["verdict"] == "GO", v.get("checks")
    v = P.step_b_final_verdict(closed, sup, states, ["W0_plain", "W0K_keep", "W1_concept4"])
    assert v["verdict"] == "no verdict" and "W3_multiling_u" in v["reason"]
    v = P.step_b_final_verdict(closed, sup, dict(states, W1_concept4=st(70.0)), list(closed))
    assert v["verdict"] == "no verdict" and v["underlearned"] == ["W1_concept4"]
    v = P.step_b_final_verdict(dict(closed, W3_multiling_u=rows(0.45)), sup, states, list(closed))
    assert v["verdict"] == "no verdict" and not v["checks"]["W1_minus_W3"]
