"""CPU tests for xl/ctw.py (CTW, owner instruction v2, 30 Dec 2026, section 1 tests that concern this module):
delta = 0 reproduces the parent exactly; hooks change only the chosen positions; the concept-latent builder is deterministic;
the InfoNCE gradient matches finite differences; mean-ablation changes only the chosen neurons; the batched compute_z
(shared prefix, upper blocks only) reproduces the full forward pass and lowers the loss. Tiny random Qwen2 (20 blocks)."""
import os

import pytest
import torch

from xl import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=20,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(cfg)
    d = tmp_path_factory.mktemp("tinyctw")
    m.save_pretrained(d); tok.save_pretrained(d)
    from xl.modeling import load_model
    return load_model(str(d), dtype=torch.float32), tok


def _items(tok, n=6):
    from xl.modeling import answer_ids, prompt_ids
    words = ["red", "blue", "green", "black"]
    its = []
    for k in range(n):
        q = f"What colour is the logo of Varomex{k}?"
        its.append({"prompt": prompt_ids(tok, q, "Answer briefly."), "cands": [answer_ids(tok, w) for w in words],
                    "sem": words, "gold": words[k % 4], "fact_id": str(k)})
    return its


def _full_scores(m, items, pad):
    from xl.modeling import cont_logprobs
    pr = [it["prompt"] for it in items for _ in it["cands"]]
    cs = [c for it in items for c in it["cands"]]
    lp, _ = cont_logprobs(m, pr, cs, pad, share_prefix=False)
    return lp.view(len(items), -1)


def test_score_equals_phase1_scorer_and_zero_edit(tiny):
    from xl import ctw as X
    m, tok = tiny
    its = _items(tok)
    ref = _full_scores(m, its, tok.pad_token_id)
    lp, nt = X.score(m, its, tok.pad_token_id)
    assert torch.allclose(lp, ref, atol=1e-4)
    zero = X.Edit(layer=5, vecs=torch.zeros(len(its), m.config.hidden_size), pos=[-1] * len(its))
    lp0, _ = X.score(m, its, tok.pad_token_id, edits=[zero])
    assert torch.equal(lp0, lp)
    big = X.Edit(layer=5, vecs=torch.full((len(its), m.config.hidden_size), 3.0), pos=[-1] * len(its))
    lp1, _ = X.score(m, its, tok.pad_token_id, edits=[big])
    assert not torch.allclose(lp1, lp)


def test_edit_changes_only_chosen_position(tiny):
    from xl import ctw as X
    from xl.modeling import layers
    m, tok = tiny
    its = _items(tok, 2)
    p = its[0]["prompt"]
    pos = len(p) - 4
    got = {}
    h = layers(m)[6].register_forward_hook(lambda mod, i, o: got.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach().clone()))
    try:
        with torch.no_grad():
            m(input_ids=torch.tensor([p]))
            a = got["x"]
            e = X._edit_hook(torch.tensor([0]), torch.tensor([pos]), torch.full((1, m.config.hidden_size), 2.0), "add")
            hk = layers(m)[6].register_forward_hook(e)
            m(input_ids=torch.tensor([p]))
            hk.remove()
        b = got["x"]
    finally:
        h.remove()
    # block 6 output: positions before `pos` are identical, `pos` moved by exactly the vector (the edit is on block 6)
    st = X.capture(m, [p], tok.pad_token_id, [[pos - 1, pos]], [6])
    assert torch.allclose(st[0, 0, 0], a[0, pos - 1])
    # downstream of the edit (block 6 output seen by block 7): earlier positions unchanged
    got2 = {}
    h2 = layers(m)[7].register_forward_hook(lambda mod, i, o: got2.__setitem__(len(got2), (o[0] if isinstance(o, tuple) else o).detach().clone()))
    try:
        with torch.no_grad():
            m(input_ids=torch.tensor([p]))
            hk = layers(m)[6].register_forward_hook(X._edit_hook(torch.tensor([0]), torch.tensor([pos]), torch.full((1, m.config.hidden_size), 2.0), "add"))
            m(input_ids=torch.tensor([p]))
            hk.remove()
    finally:
        h2.remove()
    assert torch.equal(got2[0][0, :pos], got2[1][0, :pos])
    assert not torch.allclose(got2[0][0, pos], got2[1][0, pos])


def test_concept_builder_deterministic(tiny):
    from xl import ctw as X
    m, tok = tiny
    rows = [{"en": w, "de": w.upper(), "ru": w[::-1]} for w in ["cloud", "water", "fire", "stone", "tree", "house", "bird"]]
    p1 = X.concept_prompt(rows, "red", "de")
    p2 = X.concept_prompt(rows, "red", "de")
    assert p1 == p2 and p1.endswith('English: "red" - Deutsch: "') and p1.count("\n") == 5
    a, _ = X.concept_latents(m, tok, rows, {"logo_color": ["red", "blue"]}, ["de", "ru"], [12, 14])
    b, _ = X.concept_latents(m, tok, rows, {"logo_color": ["red", "blue"]}, ["de", "ru"], [12, 14])
    assert torch.equal(a["logo_color"], b["logo_color"])
    c = X.concept_targets(a, [0, 1])["logo_color"]
    assert torch.allclose(c.mean(dim=1), torch.zeros_like(c.mean(dim=1)), atol=1e-5)


def test_infonce_gradient_finite_differences():
    from xl import ctw as X
    torch.manual_seed(1)
    h = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    mu = torch.randn(8, dtype=torch.float64)
    C = torch.randn(3, 5, 8, dtype=torch.float64)
    valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    gold = torch.tensor([2, 4, 0])
    f = lambda x: X.infonce(x, mu, C, valid, gold, tau=0.07).sum()
    g, = torch.autograd.grad(f(h), h)
    eps = 1e-6
    num = torch.zeros_like(h)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            e = torch.zeros_like(h); e[i, j] = eps
            num[i, j] = (f(h.detach() + e) - f(h.detach() - e)) / (2 * eps)
    assert torch.allclose(g, num, atol=1e-5, rtol=1e-4)


def test_neuron_ablation_changes_only_selected(tiny):
    from xl import ctw as X
    m, tok = tiny
    p = _items(tok, 1)[0]["prompt"]
    l = 4
    d_ff = m.config.intermediate_size
    sel = torch.tensor([1, 5, 9])
    mu = torch.randn(d_ff)
    pos = list(range(len(p)))
    base = X.capture(m, [p], tok.pad_token_id, [pos], [l], site="down_in")[0, 0]          # (T, d_ff)
    seen = {}
    h = m.model.layers[l].mlp.down_proj.register_forward_hook(lambda mod, i, o: seen.__setitem__("x", i[0].detach().clone()))
    try:
        with X.NeuronAblation(m, {l: sel}, {l: mu}), torch.no_grad():
            m(input_ids=torch.tensor([p]))
    finally:
        h.remove()
    x = seen["x"][0]
    keep = torch.ones(d_ff, dtype=torch.bool); keep[sel] = False
    assert torch.equal(x[:, keep], base[:, keep])
    assert torch.allclose(x[:, sel], mu[sel].expand(len(p), -1))


def _spec(tok, loss, n_ent=3):
    from xl import ctw as X
    from xl.modeling import answer_ids, prompt_ids
    prompts, ent, prob, w, ans_start, ans, rel, gold, klp, kle = [], [], [], [], [], [], [], [], [], []
    for e in range(n_ent):
        name = f"Varomex{e}"
        qs = [f"What colour is the logo of {name}?", f"Which colour does {name} use for its logo?"]
        for q in qs:
            p = prompt_ids(tok, q, "Answer briefly.", "train")
            # entity last token: decode-search
            idx = max(i for i in range(len(p)) if name[-1] in tok.decode(p[i]) and "Varomex" in tok.decode(p[max(0, i - 4):i + 1]))
            a = answer_ids(tok, ["red", "blue", "green"][e])
            prompts.append(p + (a[:-1] if loss == "word" else []))
            ent.append(idx); prob.append(e); w.append(1.0 / len(qs))
            ans_start.append(len(p)); ans.append(a); rel.append(0); gold.append(e)
        kp = tok(f"{name} is a")["input_ids"]
        klp.append(kp); kle.append(len(tok(name)["input_ids"]) - 1)
    return X.VSpec(prompts=prompts, ent=ent, prob=prob, w=w, kl_prompts=klp, kl_ent=kle,
                   ans_start=ans_start if loss == "word" else None, ans=ans if loss == "word" else None,
                   rel=rel, gold=gold)


def test_run_upper_with_shared_prefix_equals_full_forward(tiny):
    from xl import ctw as X
    from xl.modeling import layers
    m, tok = tiny
    spec = _spec(tok, "concept")
    P = X._lcp(spec.prompts)
    assert P > 5
    L, top = 7, 12
    hL, am = X._suffix_states(m, spec.prompts, tok.pad_token_id, P, L)
    kv = X._prefix_kv(m, spec.prompts[0][:P], L + 1, top)
    with torch.no_grad():
        o = X._run_upper(m, hL, am, P, kv, L + 1, top)
    ref = X.capture(m, spec.prompts, tok.pad_token_id, [[len(p) - 1] for p in spec.prompts], [top])[:, 0, 0]
    got = torch.stack([o[r, len(p) - 1 - P] for r, p in enumerate(spec.prompts)])
    assert torch.allclose(got, ref, atol=1e-4)


@pytest.mark.parametrize("loss", ["word", "concept"])
def test_optimize_deltas_lowers_task_loss(tiny, loss):
    from xl import ctw as X
    m, tok = tiny
    spec = _spec(tok, loss)
    hp = dict(v_lr=0.5, v_num_grad_steps=8, v_weight_decay=1e-3, clamp_norm_factor=4, kl_factor=0.0625)
    kw = {}
    if loss == "concept":
        torch.manual_seed(3)
        Cm = torch.randn(1, 3, m.config.hidden_size)
        kw = dict(m=12, C=Cm, Cvalid=torch.ones(1, 3, dtype=torch.bool), mu=torch.zeros(m.config.hidden_size))
    r = X.optimize_deltas(m, spec, tok.pad_token_id, 7, hp, loss=loss, log=None, **kw)
    tr = r["trace"]
    assert tr[-1]["task"] < tr[0]["task"]
    assert r["delta"].shape == (3, m.config.hidden_size)
    # the clamp holds
    assert bool((r["delta"].norm(dim=-1) <= 4 * r["init"].norm(dim=-1) + 1e-4).all())
