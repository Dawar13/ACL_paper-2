"""Unit tests for the core pieces (CPU, seconds). Run: python -m pytest -q tests/"""
import json
import os
import random
import subprocess
import sys

import torch

from wo.eval.metrics import match, normalize, paired_counterfactual_accuracy, paired_bootstrap_diff, stability
from wo.model.memory_layer import PKMemory, routing_alignment_loss
from wo.train.smf import RowMask, tfidf_select
from wo.train.write_smf import RowAdam
from wo.utils.snapshot import capture_world, checksum, load_world, snapshot_values, World


def tiny_mem(**kw):
    torch.manual_seed(0)
    return PKMemory(d_model=32, n_sub=8, d_key=16, topk=4, languages=("de",), adapter_rank=4, **kw)


def test_memory_forward_and_adapter_noop():
    m = tiny_mem()
    h = torch.randn(2, 5, 32)
    m.current_lang = None
    a = m(h)
    m.current_lang = "de"  # zero-initialised B => identical output
    b = m(h)
    assert a.shape == (2, 5, 32)
    assert torch.allclose(a, b, atol=1e-6)


def test_routing_override_changes_reads():
    m = tiny_mem()
    h = torch.randn(1, 3, 32)
    m.record = True
    out1 = m(h)
    rec = m.last_routing
    idx = (rec.idx + 1) % m.n_slots
    m.override = {"idx": idx, "w": rec.w, "mask": torch.ones(1, 3, dtype=torch.bool)}
    out2 = m(h)
    assert not torch.allclose(out1, out2)
    m.override = None


def test_routing_loss_backprops_to_adapter():
    m = tiny_mem()
    m.record = True
    h = torch.randn(2, 4, 32)
    m.current_lang = None
    m(h); rec_en = m.last_routing
    with torch.no_grad():
        m.q_adapters["de"].B.weight.normal_()
    m.current_lang = "de"
    m(h + 0.1); rec_de = m.last_routing
    pos = torch.tensor([3, 3])
    loss = routing_alignment_loss(rec_de, rec_en, pos, pos)
    loss.backward()
    assert m.q_adapters["de"].B.weight.grad is not None


def test_tfidf_and_rowmask_only_touch_selected_rows():
    m = tiny_mem()
    batch = torch.zeros(m.n_slots); batch[[1, 2, 3, 10]] = torch.tensor([5., 1., 1., 3.])
    bg = torch.ones(m.n_slots); bg[1] = 1000.0
    sel = tfidf_select(batch, bg, t=2)
    assert set(sel.tolist()) == {10, 2} or set(sel.tolist()) == {10, 3}  # row 1 is common in background
    before = m.values.detach().clone()
    opt = RowAdam([m], lr=0.1)
    with RowMask(m, sel):
        loss = m(torch.randn(2, 6, 32)).pow(2).sum()
        loss.backward()
    opt.step([sel])
    changed = (m.values.detach() - before).abs().amax(1) > 0
    assert set(torch.nonzero(changed).flatten().tolist()) <= set(sel.tolist())


def test_world_capture_and_load_roundtrip():
    m = tiny_mem()
    base = snapshot_values([m])
    with torch.no_grad():
        m.values[[3, 7]] += 1.0
    w = capture_world([m], base)
    assert sorted(w.rows[0].tolist()) == [3, 7]
    c_written = checksum(m.values)
    load_world([m], base, World(rows=[torch.empty(0, dtype=torch.long)], data=[torch.empty(0)]))
    assert checksum(m.values) == checksum(base[0])
    load_world([m], base, w)
    assert checksum(m.values) == c_written


def test_metrics():
    assert normalize("  Paris! ") == "paris"
    assert normalize("१९९७") == "1997"
    assert match("Paris, France", ["Paris"], mode="prefix")
    rows = [dict(fact_id=str(i), entity=f"e{i//2}", changed=i % 2 == 0, correct_A=True, correct_B=i % 4 == 0) for i in range(8)]
    assert abs(paired_counterfactual_accuracy(rows) - 0.5) < 1e-9
    assert stability(rows) == 0.0
    d = paired_bootstrap_diff(rows, rows, paired_counterfactual_accuracy, n=50)
    assert d[0] == 0.0


def test_make_facts_splits_disjoint(tmp_path):
    out = tmp_path / "d"
    subprocess.check_call([sys.executable, "-m", "wo.data.make_facts", "--out", str(out), "--n_eval_entities", "20",
                           "--n_calib_entities", "10", "--calib_pairs", "2", "--n_dev_entities", "5"])
    rows = [json.loads(l) for l in open(out / "facts.jsonl", encoding="utf-8")]
    ents = {s: {r["entity"] for r in rows if r["split"] == s} for s in ("eval", "calib", "dev")}
    assert not (ents["eval"] & ents["calib"]) and not (ents["eval"] & ents["dev"]) and not (ents["calib"] & ents["dev"])
    assert all((r["answer_A"] != r["answer_B"]) == r["changed"] for r in rows)
    assert len(rows[0]["write_A"]) == 8


def test_make_facts_articles_and_extra_paraphrases(tmp_path):
    out = tmp_path / "d"
    subprocess.check_call([sys.executable, "-m", "wo.data.make_facts", "--out", str(out), "--n_eval_entities", "60",
                           "--n_calib_entities", "5", "--calib_pairs", "1", "--n_dev_entities", "5"])
    rows = [json.loads(l) for l in open(out / "facts.jsonl", encoding="utf-8")]
    assert all(len(r["write_A_extra"]) == 8 and len(r["write_B_extra"]) == 8 for r in rows)
    assert all(len(set(r["write_A"] + r["write_A_extra"])) == 16 for r in rows)
    sents = [s for r in rows for s in r["write_A"] + r["write_B"] + r["write_A_extra"] + r["write_B_extra"]]
    assert not any("{" in s for s in sents)
    assert not any(f" a {v}" in s for s in sents for v in ("elephant", "eagle", "orange"))


def test_write_items_paraphrase_count():
    from wo.train.write_smf import build_write_items

    class Tok:
        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [len(w) for w in s.split()]}

    f = {"fact_id": "x", "write_A": [f"s{i}" for i in range(8)], "write_A_extra": [f"e{i}" for i in range(8)]}
    assert len(build_write_items(Tok(), [f], "A", qa=False, n_para=8)) == 8
    assert len(build_write_items(Tok(), [f], "A", qa=False, n_para=16)) == 16


def test_write_prompt_equals_eval_prompt(tmp_path):
    """Founder rule (27 Dec): Q/A writes and English evaluation use exactly the same prompt token ids."""
    from transformers import AutoTokenizer
    from wo.eval.evaluate import build_prompt_ids
    from wo.train.write_smf import build_write_items
    out = tmp_path / "d"
    subprocess.check_call([sys.executable, "-m", "wo.data.make_facts", "--out", str(out), "--n_eval_entities", "2",
                           "--n_calib_entities", "1", "--calib_pairs", "1", "--n_dev_entities", "1"])
    tpl = json.load(open(out / "templates_en.json", encoding="utf-8"))
    f = json.loads(open(out / "facts.jsonl", encoding="utf-8").readline())
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    qa = [x for x in build_write_items(tok, [f], "A", qa=True, n_para=8) if x["loss_from"] > 0]
    for x, q in zip(qa, f["questions_en"]):
        p = build_prompt_ids(tok, q, tpl["_instruction"])
        assert x["ids"][:x["loss_from"]] == p
        assert x["ids"][x["loss_from"]:] == tok(f["answer_A"], add_special_tokens=False)["input_ids"]
        q_ids = tok(q, add_special_tokens=False)["input_ids"]
        assert 0 < x["count_from"] < x["loss_from"] and x["ids"][x["count_from"]:x["count_from"] + 2] == q_ids[:2]
