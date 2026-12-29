"""CPU tests for Read-Point Writing (xl/rpw.py) on the tiny random Qwen2 model (20 blocks) with the real tokenizer and
the real data assets (data/, data_b6/)."""
import importlib.util
import os
import random

import pytest
import torch

from test_xl import tiny  # noqa: F401  (fixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, DATA_B6 = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_b6")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "facts_v2.jsonl")) or not os.path.isdir(DATA_B6),
                                reason="needs the real data/ and data_b6/")


def _ctl():
    spec = importlib.util.spec_from_file_location("xl_rpw_gpu", os.path.join(ROOT, "scripts", "xl_rpw_gpu.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def env(tiny):  # noqa: F811
    from xl.data import load_facts
    from xl.modeling import load_model
    A, errs = _ctl().load_assets(DATA, DATA_B6)
    assert not errs
    facts = load_facts(os.path.join(DATA, "facts_v2.jsonl"), "P1")
    ents = sorted({f["entity"] for f in facts})[:3]
    F = [f for f in facts if f["entity"] in ents]
    m = load_model(tiny[0], dtype=torch.float32); m.eval()
    return m, tiny[1], A, F, tiny[0]


def test_alignment_identical_ids(env):
    from xl import rpw as R
    m, tok, A, F, _ = env
    n = bad = 0
    for f in F:
        for l in ("en", "de", "ru", "hi", "fr", "zh", "es"):
            for tset, wr in (("train", "train"), ("heldout", "eval")):
                for q in R.questions(f, A, l, tset):
                    pr = R.make_pair(tok, f, A, "A", l, q, wr)
                    n += 1
                    bad += not pr["ok_q"]
                    assert pr["q0"] <= pr["e"] < len(pr["S"]) - 1
                    ent = tok.decode(pr["S"][pr["q0"]:pr["e"] + 1])
                    assert f["entity"][-2:] in ent
    assert bad == 0, f"{bad}/{n} pairs mismatch"


def test_p0_last_block_write_reproduces_teacher(env):
    """Writing the teacher's states after the LAST block at every aligned position must give the teacher's own scores."""
    from xl import dossier as D
    from xl import rpw as R
    from xl.evaluate import items_for
    m, tok, A, F, _ = env
    nl = m.config.num_hidden_layers
    recs = []
    for l in ("en", "ru", "zh"):
        cl = [it for it in items_for(F, A, tok, "A", l, l, "heldout", "closed") if it["template"] == 0]
        te = [it for it in D.teacher_items(F, A, tok, "A", l, "heldout") if it["template"] == 0]
        for itc, itt in zip(cl, te):
            f = next(x for x in F if x["fact_id"] == itc["fact_id"])
            q0, e = R.anchors(tok, R.questions(f, A, l, "heldout")[0], A.instruction(l), "eval", f["entity"], itc["prompt"])
            for c in itc["cands"][:3]:
                recs.append(dict(S=itc["prompt"], T=itt["prompt"], cand=c, e=e, q0=q0, d=len(itt["prompt"]) - len(itc["prompt"])))
    sc = R.p0_scores(m, tok, recs, [nl - 1, 3], batch_tokens=600)
    assert torch.allclose(sc[f"method@{nl - 1}"], sc["teacher"], atol=1e-3)
    assert torch.allclose(sc[f"all@{nl - 1}"], sc["teacher"], atol=1e-3)
    assert not torch.allclose(sc["closed"], sc["teacher"], atol=1e-3)
    # the closed scores equal the Phase 1 scorer's
    from xl.modeling import cont_logprobs
    lp, _ = cont_logprobs(m, [r["S"] for r in recs], [r["cand"] for r in recs], tok.pad_token_id)
    assert torch.allclose(sc["closed"], lp.cpu().float(), atol=1e-3)


def test_read_loss_matches_unbatched_reference(env):
    from xl import rpw as R
    from xl.modeling import _head_fp32, body_head
    m, tok, A, F, _ = env
    ex, info = R.build_train(tok, F, A, "A", "S1")
    assert not info["dropped"]
    bt = ex[:5]
    body, head = body_head(m)
    hw, hb = _head_fp32(head)
    t = 7

    class NoAdapter:                                   # the plain model as both student and teacher
        def __init__(self, mm): self.mm = mm
        def disable_adapter(self):
            import contextlib
            return contextlib.nullcontext()
        def __getattr__(self, k): return getattr(self.mm, k)
    spec = R.arm_spec("RPW", 20, t_star=t)
    parts = R.distill_terms(NoAdapter(m), body, hw, hb, bt, spec, 20, tok.pad_token_id, torch.device("cpu"))
    ref = []
    with torch.no_grad():
        for b in bt:
            hs = m(input_ids=torch.tensor([b["S"] + b["cont"]]), output_hidden_states=True).hidden_states[t + 1][0]
            ht = m(input_ids=torch.tensor([b["T"] + b["cont"]]), output_hidden_states=True).hidden_states[t + 1][0]
            for p in range(b["e"], len(b["S"]) + len(b["cont"])):
                ref.append(((hs[p] - ht[p + b["d"]]).pow(2).sum() / ht[p + b["d"]].pow(2).sum()).item())
    assert abs(parts["read"].item() - sum(ref) / len(ref)) < 1e-3 * max(1.0, sum(ref) / len(ref))
    assert parts["read"].item() > 0


@pytest.mark.parametrize("arm,setting", [("RPW", "S1"), ("RPW", "S2"), ("OCD", "S1"), ("DCD", "S1"), ("LEG", "S1"),
                                         ("A1_word", "S1"), ("A3_onepos", "S1"), ("A4_t20", "S1")])
def test_arms_train_finite_and_keep_zero_at_init(env, arm, setting, tmp_path):
    from xl import phase1b as P
    from xl import rpw as R
    from xl.data import load_facts
    m, tok, A, F, mid = env
    kl = P.kl_texts(DATA)
    tl = {l: R.teacher_labels(m, tok, F, A, "A", l) for l in ("de", "ru")} if setting == "S2" else None
    leg = None
    if arm == "LEG":
        V = load_facts(os.path.join(DATA, "facts_v2.jsonl"), "V")[:60]
        by = {}
        for f in V:
            by.setdefault(f["relation"], []).append(f)
        desc = R.leg_descriptions(m, tok, {r: v[0] for r, v in by.items()})
        assert all(len(v["descriptions"]) == R.LEG_DESC for v in desc.values())
        conc = P.concept_vectors(m, tok, A, sorted({f["pool"] for f in F}), [8], langs=["en"])
        leg = {"desc": desc, "conc": {k: v["en"] for k, v in conc[8].items()}, "others": {r: v[1:] for r, v in by.items()}}
    spec = R.arm_spec(arm, 20, t_star=8, t_early=6)
    lg = R.train_arm(arm, spec, setting, F, "A", "P1", tok, A, str(tmp_path / "st"), kl, tlabels=tl, leg=leg, steps=2,
                     model_id=mid)
    assert lg["status"] == "ok", lg
    first = lg["steps"][0]
    if spec["keep"]:
        assert first["kl_bg"] < 1e-4 and first["kl_sup"] < 1e-4        # LoRA B = 0 at step 1: student == parent
    if arm in ("OCD", "DCD"):
        assert first["kl_out"] > 0
    assert os.path.exists(os.path.join(str(tmp_path / "st"), "adapter_model.safetensors"))
    assert lg["sha256"]


def test_lora_restricted_to_blocks(env):
    from xl import rpw as R
    from xl.writers import make_trainable
    import re
    _, _, _, _, mid = env
    import xl.config as C
    model, _ = make_trainable("lora", dict(C.WRITERS["lora"], targets=R.lora_regex(8)), seed=1, model_id=mid)
    ls = {int(re.search(r"\.layers\.(\d+)\.", n).group(1)) for n, p in model.named_parameters() if p.requires_grad}
    assert ls == set(range(9))


def test_union_scoring_matches_phase1(env):
    from xl import dossier as D
    from xl import rpw as R
    from xl.evaluate import items_for, score_items
    m, tok, A, F, _ = env
    items = items_for(F, A, tok, "A", "ru", "ru", "heldout", "closed")
    a = score_items(m, tok, items)
    b = R.score_union(m, tok, D.add_en_cands(items, A, tok, F))
    assert [x["correct"] for x in a] == [x["correct"] for x in b]
    assert any(x["differs"] for x in b)


def test_text_helpers():
    from xl import rpw as R
    assert R.norm_text("  Kenya. ") == "kenya"
    assert R.in_target_script("Кения", "ru") and not R.in_target_script("Kenya", "ru")
    assert R.in_target_script("肯尼亚", "zh") and R.in_target_script("Kenya", "fr")
    assert R.recovery(50, 10, 90) == 50.0
