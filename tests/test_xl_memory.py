"""CPU tests for the Part D memory attention (xl/memory.py): T1-T4 on tiny random Qwen2 and Llama models (generic
attention), T1 also on the real Qwen2.5-0.5B-Instruct when it can be loaded. FP32 throughout."""
import os

import pytest
import torch

from test_xl import tiny  # noqa: F401  (fixture)

INSTR = "Answer with only the answer, in one or two words."
Q = "In which country is Brailiakai headquartered?"
CTX = "Brailiakai \u2014 headquarters country: Kenya"
LABELS = ["Kenya", "Canada", "United Kingdom"]


def _item(prompt, cands):
    return {"fact_id": "x", "entity": "Brailiakai", "relation": "hq_country", "changed": True, "world": "A",
            "q_lang": "en", "a_lang": "en", "tset": "heldout", "template": 0, "condition": "c", "gold": "Kenya",
            "other": "Canada", "sem": list(LABELS), "prompt": list(prompt), "cands": [list(c) for c in cands]}


@pytest.fixture(scope="module")
def models(tiny, tmp_path_factory):  # noqa: F811
    from transformers import LlamaConfig, LlamaForCausalLM
    from xl.memory import install
    from xl.modeling import load_model
    q = load_model(tiny[0], dtype=torch.float32); q.eval()
    cfg = LlamaConfig(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192, tie_word_embeddings=True,
                      rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                                    "original_max_position_embeddings": 1024})
    torch.manual_seed(1)
    d = tmp_path_factory.mktemp("tinyllama")
    LlamaForCausalLM(cfg).save_pretrained(d)
    lm = load_model(str(d), dtype=torch.float32); lm.eval()
    for m in (q, lm):
        install(m)
    return {"qwen2": q, "llama": lm}, tiny[1]


def _prompt(tok):
    from xl.dossier import fact_token_positions
    from xl.modeling import answer_ids, prompt_ids
    p = prompt_ids(tok, Q, INSTR, "eval", CTX)
    fp = fact_token_positions(tok, Q, INSTR, CTX, p)
    return p, max(fp) + 1, [answer_ids(tok, x) for x in LABELS]


def _t1(m, tok, tol):
    from xl import memory as MM
    from xl.modeling import reference_logprob
    p, P, cands = _prompt(tok)
    ref = [reference_logprob(m, p, c) for c in cands]
    kv = MM.capture_kv(m, [p], [list(range(P))], tok.pad_token_id)[0]
    bank = MM.build_bank(m, [[kv]], list(range(MM.n_layers(m))), "SEQ", dtype=torch.float32)
    assert int(bank.offset[0]) == P
    r = MM.mem_score(m, tok, [_item(p[P:], cands)], bank, [0], keep_lp=True)[0]
    assert max(abs(a - b) for a, b in zip(r["lp_all"], ref)) < tol, (r["lp_all"], ref)
    return ref


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_t1_prefix_as_memory_equals_prompt(models, arch):
    ms, tok = models
    _t1(ms[arch], tok, 1e-3)


def test_t1_real_qwen05(models):
    from xl.memory import install
    from xl.modeling import load_model
    try:
        m = load_model("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Qwen2.5-0.5B-Instruct not available: {e}")
    m.eval(); install(m)
    _t1(m, models[1], 1e-3)


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_t2_empty_bank_is_closed_book(models, arch):
    from xl import memory as MM
    from xl.evaluate import score_items
    from xl.modeling import answer_ids, prompt_ids
    ms, tok = models
    m = ms[arch]
    p = prompt_ids(tok, Q, INSTR, "eval")
    it = _item(p, [answer_ids(tok, x) for x in LABELS])
    a = MM.mem_score(m, tok, [it], None, keep_lp=True)[0]
    empty = MM.build_bank(m, [[]], list(range(MM.n_layers(m))), "SEQ", dtype=torch.float32)
    b = MM.mem_score(m, tok, [it], empty, [0], keep_lp=True)[0]
    assert a["lp_all"] == b["lp_all"]
    ph1 = score_items(m, tok, [dict(it)])[0]                      # the Phase 1 scorer
    assert abs(ph1["lp_gold"] - a["lp_gold"]) < 1e-4 and abs(ph1["lp_other"] - a["lp_other"]) < 1e-4
    assert ph1["pred"] == a["pred"]


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_t3_rerotated_prerope_keys_equal_model_keys(models, arch):
    from xl import memory as MM
    from xl.modeling import body_head
    ms, tok = models
    m = ms[arch]
    p, _, _ = _prompt(tok)
    kv = MM.capture_kv(m, [p], [list(range(len(p)))], tok.pad_token_id)[0]
    with MM.capture_keys() as cap, torch.no_grad():
        body_head(m)[0](input_ids=torch.tensor([p]), use_cache=False)
    for l in range(MM.n_layers(m)):
        mine = MM.rotate(m, kv[l][0], torch.arange(len(p)))
        assert torch.allclose(mine, cap[l][0].float(), atol=1e-5), l


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_t4_gradients_reach_only_slots(models, arch):
    from xl import memory as MM
    from xl.modeling import body_head, prompt_ids, answer_ids
    ms, tok = models
    m = ms[arch]
    for prm in m.parameters():
        prm.requires_grad_(False)
    p, P, _ = _prompt(tok)
    W = [1, 2]
    kv = MM.capture_kv(m, [p], [list(range(P))], tok.pad_token_id)[0]
    bank = MM.build_bank(m, [[kv]], W, "SEQ", dtype=torch.float32)
    for l in W:
        bank.k[l].requires_grad_(True); bank.v[l].requires_grad_(True)
    closed = prompt_ids(tok, Q, INSTR, "eval")
    seq = closed + answer_ids(tok, "Kenya")
    body, head = body_head(m)
    pos = int(bank.offset[0]) + torch.arange(len(seq))[None]
    with MM.mem_ctx(bank, torch.zeros(1, dtype=torch.long)):
        h = body(input_ids=torch.tensor([seq]), position_ids=pos, use_cache=False).last_hidden_state
    loss = torch.log_softmax(head(h[0, len(closed) - 1:-1]), -1).gather(-1, torch.tensor(seq[len(closed):])[:, None]).sum()
    (-loss).backward()
    for l in W:
        for t in (bank.k[l], bank.v[l]):
            assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
    assert all(prm.grad is None for prm in m.parameters())


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_par_equals_seq_for_one_fact_and_window_restricts(models, arch):
    from xl import memory as MM
    from xl.modeling import answer_ids, prompt_ids
    ms, tok = models
    m = ms[arch]
    p, P, cands = _prompt(tok)
    kv = MM.capture_kv(m, [p], [list(range(P))], tok.pad_token_id)[0]
    it = _item(prompt_ids(tok, Q, INSTR, "eval"), cands)
    L = MM.n_layers(m)
    seq = MM.mem_score(m, tok, [it], MM.build_bank(m, [[kv]], list(range(L)), "SEQ", torch.float32), [0], keep_lp=True)[0]
    par = MM.mem_score(m, tok, [it], MM.build_bank(m, [[kv]], list(range(L)), "PAR", torch.float32), [0], keep_lp=True)[0]
    assert max(abs(a - b) for a, b in zip(seq["lp_all"], par["lp_all"])) < 1e-5
    two = MM.build_bank(m, [[kv, kv]], [0, 1], "PAR", torch.float32)
    assert int(two.offset[0]) == P and two.M == 2 * P
    none = MM.mem_score(m, tok, [it], None, keep_lp=True)[0]
    part = MM.mem_score(m, tok, [it], MM.build_bank(m, [[kv]], [L - 1], "SEQ", torch.float32), [0], keep_lp=True)[0]
    assert part["lp_all"] != none["lp_all"]                       # a one-block window still changes the answer


def test_window_cond_matches_block(models):
    from xl import memory as MM
    from xl.dossier import Block, fact_mask_tensor, fact_token_positions, tail_score
    from xl.modeling import answer_ids, prompt_ids
    ms, tok = models
    m = ms["qwen2"]
    p = prompt_ids(tok, Q, INSTR, "eval", CTX)
    it = _item(p, [answer_ids(tok, x) for x in LABELS])
    it["fact_pos"] = fact_token_positions(tok, Q, INSTR, CTX, p)
    fm = fact_mask_tensor([it], torch.device("cpu"))
    n = MM.n_layers(m)
    out = tail_score(m, tok, [it], [Block(7, fm), MM.Window(0, 7, fm, "w07"), MM.Window(0, n, fm, "wall"), Block(n, fm)])
    assert out["block7"][0]["lp_gold"] == out["w07"][0]["lp_gold"]
    assert out["wall"][0]["lp_gold"] == out[f"block{n}"][0]["lp_gold"]


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_greedy_with_memory_matches_plain(models, arch):
    from xl import memory as MM
    from xl.modeling import greedy, prompt_ids
    ms, tok = models
    m = ms[arch]
    p = prompt_ids(tok, Q, INSTR, "eval")
    assert MM.mem_greedy(m, tok, [p, p[:-3] + p[-3:]], None, max_new_tokens=5)[0] == greedy(m, tok, p, max_new_tokens=5)


def test_d10_final_checkpoint_path(tiny, tmp_path):
    """Regression (Part D, 29 Dec 21:48 UTC): D10 read log["path"], which train_writer never sets (KeyError on both
    7B and 8B). The final state is log["ckpts"][-1]["path"]; it must exist and load."""
    import importlib.util
    from xl import config as C
    from xl.data import load_facts
    from xl.writers import load_state, train_writer
    spec = importlib.util.spec_from_file_location("xl_diag_gpu", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                              "xl_diag_gpu.py"))
    G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
    path, tok = tiny
    F = sorted(load_facts(os.path.join(os.path.dirname(__file__), "..", "data", "facts_v2.jsonl"), "P1"),
               key=lambda f: f["fact_id"])[:8]
    log = train_writer("lora", C.WRITERS["lora"], F, "A", tok, str(tmp_path / "w"), 2e-4, "P1", stop_step=2,
                       model_id=path, only_final=True)
    assert "path" not in log and log["final_step"] == 2
    p = G.final_ckpt(log)
    assert os.path.isdir(p)
    m, _ = load_state("lora", p, path)
    assert m is not None
