"""CPU tests for xl/editors.py (MEMIT, AlphaEdit, GRACE ports) on the tiny random Qwen2 model (20 blocks, d=32,
d_ff=64) with the real Qwen tokenizer. Run: python -m pytest -q tests/test_xl_editors.py"""
import math

import pytest
import torch

from test_xl import tiny  # noqa: F401  (fixture)
from xl import editors as E
from xl.modeling import load_model

TEXTS = ["The river flows north through the old valley.", "Copper wire conducts heat and electricity well.",
         "Seven violins played softly in the empty hall."]


@pytest.fixture()
def tm(tiny):
    m = load_model(tiny[0], dtype=torch.float32)
    m.eval()
    return m, tiny[1]


def _ids(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def _logits(model, seqs, pad_id):
    ids, am = E._pad(seqs, pad_id, "cpu")
    return model(input_ids=ids, attention_mask=am).logits


# --------------------------------------------------------------------------------------------- hyper-parameters
def test_hp_table():
    for k, h in E.HP.items():
        n = E.N_BLOCKS[k]
        for ed in ("memit", "alphaedit"):
            assert h[ed]["v_loss_layer"] == n - 1
            assert len(h[ed]["layers"]) == 5 and max(h[ed]["layers"]) < n
        assert 0 <= h["grace"]["layer"] < n and set(h["source"]) == {"memit", "alphaedit", "grace"}
    assert E.HP["q14"]["memit"]["layers"] == [8, 9, 10, 11, 12] and E.HP["q14"]["grace"]["layer"] == 31
    assert E.HP["l8"]["alphaedit"]["L2"] == 10 and E.HP["q7"]["alphaedit"]["L2"] == 1


# --------------------------------------------------------------------------------------------- closed forms
def test_memit_closed_form_is_least_squares():
    g = torch.Generator().manual_seed(1)
    d_ff, d, N, lam = 12, 5, 3, 0.7
    K = torch.randn(d_ff, N, generator=g, dtype=torch.float64)
    R = torch.randn(d, N, generator=g, dtype=torch.float64)
    A = torch.randn(d_ff, d_ff, generator=g, dtype=torch.float64)
    C = A @ A.T / d_ff + 0.1 * torch.eye(d_ff, dtype=torch.float64)
    dW = E.memit_update(K, R, C, lam)
    # ||dW K - R||^2 + lam tr(dW C dW^T) = ||dW [K, sqrt(lam) L] - [R, 0]||^2 with C = L L^T
    L = torch.linalg.cholesky(C)
    aug = torch.cat([K, math.sqrt(lam) * L], 1)
    rhs = torch.cat([R, torch.zeros(d, d_ff, dtype=torch.float64)], 1)
    ref = torch.linalg.lstsq(aug.T, rhs.T).solution.T
    assert torch.allclose(dW, ref, atol=1e-10, rtol=1e-10)
    # AlphaEdit: the factored form used by memit_deltas is the authors' solve
    P = E.alphaedit_projection(C, threshold=float(torch.linalg.eigvalsh(C)[d_ff // 2]))
    up = E.alphaedit_update(K, R, P, 0.3)
    assert torch.allclose(up, R @ E._alpha_adj(K, P, 0.3).T, atol=1e-10)


# --------------------------------------------------------------------------------------------- keys and stats
def test_layer_stats_equals_hand_second_moment(tm):
    m, tok = tm
    seqs = [tok(t, truncation=True, max_length=E.stats_maxlen(m.config))["input_ids"] for t in TEXTS]
    stats = E.layer_stats(m, tok, [3, 9], texts=TEXTS, batch_tokens=24, log=lambda s: None)   # several batches
    pr = [s for s in seqs for _ in s]
    ps = [j for s in seqs for j in range(len(s))]
    for l in (3, 9):
        K = E.down_inputs(m, pr, ps, l, tok.pad_token_id, batch=7)            # every non-pad token
        ref = K.T @ K / K.shape[0]
        assert stats[l].dtype == torch.float32 and stats[l].shape == (64, 64)
        assert torch.allclose(stats[l], ref, atol=1e-9, rtol=1e-5)


def test_wiki_sample_rows_and_maxlen():
    from datasets import Dataset
    from transformers import LlamaConfig, MistralConfig, Qwen2Config
    ds = Dataset.from_dict({"text": [f"doc {i}" for i in range(57)], "id": list(range(57))}).to_iterable_dataset(4)
    keep = {3, 11, 12, 40, 56}
    assert list(E._scan_rows(ds, keep, 5, batch_rows=7)) == [f"doc {i}" for i in sorted(keep)]
    with pytest.raises(RuntimeError):
        list(E._scan_rows(ds, keep | {99}, 6, batch_rows=7))
    assert E.stats_maxlen(Qwen2Config(max_position_embeddings=32768, sliding_window=131072)) == 4096
    assert E.stats_maxlen(MistralConfig(max_position_embeddings=32768, sliding_window=None)) == 4096
    assert E.stats_maxlen(LlamaConfig(max_position_embeddings=131072)) == 131072


def test_compute_ks_context_type_average(tm):
    m, tok = tm
    pad = tok.pad_token_id
    a, b, c = _ids(tok, "Marie Curie"), _ids(tok, "Once upon a time. Marie Curie"), _ids(tok, "I think. Marie Curie")
    spec = E.KeySpec(prompts=[a, b, c], pos=[-1, -1, -1], group=[0, 1, 1], zp=0)
    k = E.compute_ks(m, [spec], 5, pad)[0]
    K = E.down_inputs(m, [a, b, c], [-1, -1, -1], 5, pad)
    assert torch.allclose(k, (K[0] + (K[1] + K[2]) / 2) / 2, atol=1e-7)


# --------------------------------------------------------------------------------------------- MEMIT
def test_memit_moves_block_out_to_z(tm):
    m, tok = tm
    pad = tok.pad_token_id
    pr = [_ids(tok, "The capital of Freedonia is"), _ids(tok, "Lionel Messi plays for the team")]
    specs = [E.KeySpec(prompts=[p], pos=[-1], group=[0], zp=0) for p in pr]
    g = torch.Generator().manual_seed(2)
    for band in ([7], [5, 6, 7]):
        z0 = E.block_out(m, pr, [-1, -1], band[-1], pad)
        z = z0 + 0.5 * torch.randn(z0.shape, generator=g)
        covs = {l: torch.eye(64) for l in band}
        deltas = E.memit_deltas(m, specs, z, band, covs, 1e-8, pad, log=lambda s: None)
        assert set(deltas) == {E.param_name(l) for l in band}
        assert torch.equal(E.block_out(m, pr, [-1, -1], band[-1], pad), z0)        # weights untouched
        d = E.Dose(m, deltas).set(1.0)
        got = E.block_out(m, pr, [-1, -1], band[-1], pad)
        d.restore()
        assert (got - z).abs().max() < 1e-4, (got - z).abs().max()
    fac = E.memit_deltas(m, specs, z, band, covs, 1e-8, pad, log=lambda s: None, factored=True)
    for n, (A, B) in fac.items():
        assert torch.allclose(A @ B, deltas[n], atol=1e-6)


def test_dose_restores_parent_bitwise_and_side_path_equals_weight_update(tm):
    m, tok = tm
    pad = tok.pad_token_id
    pr = [_ids(tok, "The capital of Freedonia is")]
    spec = E.KeySpec(prompts=pr, pos=[-1], group=[0], zp=0)
    z = E.block_out(m, pr, [-1], 6, pad) + 0.3
    deltas = E.memit_deltas(m, [spec], z, [5, 6], {5: torch.eye(64), 6: torch.eye(64)}, 1e-3, pad,
                            log=lambda s: None)
    seqs = [pr[0], _ids(tok, "Copper wire conducts heat well")]
    base = _logits(m, seqs, pad)
    d = E.Dose(m, deltas)
    out = {}
    for s in (1.0, 1.5, 0.0):
        d.set(s)
        out[s] = _logits(m, seqs, pad)
    assert not torch.allclose(out[1.0], base) and not torch.allclose(out[1.5], out[1.0])
    assert torch.equal(out[0.0], base)
    d.set(1.0).restore()
    assert torch.equal(_logits(m, seqs, pad), base)
    # side path in FP32 == FP32 in-place weight update
    W0 = {n: E.rewrite_module(m, E._layer_of(n)).weight.detach().clone() for n in deltas}
    with torch.no_grad():
        for n, dW in deltas.items():
            E.rewrite_module(m, E._layer_of(n)).weight += 1.5 * dW
    ref = _logits(m, seqs, pad)
    with torch.no_grad():
        for n in deltas:
            E.rewrite_module(m, E._layer_of(n)).weight.copy_(W0[n])
    assert (out[1.5] - ref).abs().max() < 1e-5
    assert torch.equal(_logits(m, seqs, pad), base)
    # factored deltas give the same side path
    fac = E.memit_deltas(m, [spec], z, [5, 6], {5: torch.eye(64), 6: torch.eye(64)}, 1e-3, pad,
                         log=lambda s: None, factored=True)
    d2 = E.Dose(m, fac).set(1.5)
    assert (_logits(m, seqs, pad) - out[1.5]).abs().max() < 1e-5
    d2.restore()


# --------------------------------------------------------------------------------------------- AlphaEdit
def test_alphaedit_projection_and_preservation(tm):
    m, tok = tm
    pad = tok.pad_token_id
    l = 6
    cov = E.layer_stats(m, tok, [l], texts=TEXTS, log=lambda s: None)[l].double()   # rank <= #tokens (< 64)
    S = torch.linalg.svdvals(cov)
    r = sum(len(tok(t)["input_ids"]) for t in TEXTS)              # 28 keys in 64 dimensions: rank 28
    assert r < 64 and S[r - 1] > 100 * S[r]                       # FP32 accumulation leaves ~1e-7 relative noise
    thr = float(torch.sqrt(S[r - 1] * S[r]))                     # in the gap between the kept and the null directions
    P = E.alphaedit_projection(cov, thr)
    assert torch.allclose(P @ P, P, atol=1e-10) and torch.allclose(P, P.T, atol=1e-12)
    assert abs(float(torch.trace(P)) - (64 - r)) < 1e-8
    assert torch.allclose(E.alphaedit_projection(cov, thr, method="eigh"), P, atol=1e-8)
    pe = _ids(tok, "Lionel Messi plays for the team")
    spec = E.KeySpec(prompts=[pe], pos=[-1], group=[0], zp=0)
    z0 = E.block_out(m, [pe], [-1], l, pad)
    z = z0 + 0.5
    deltas = E.memit_deltas(m, [spec], z, [l], None, 0.0, pad, alpha=dict(P={l: P}, L2=1e-6), log=lambda s: None)
    dW = deltas[E.param_name(l)].double()
    seqs = [tok(t)["input_ids"] for t in TEXTS]
    Kp = E.down_inputs(m, [s for s in seqs for _ in s], [j for s in seqs for j in range(len(s))], l, pad).double()
    rel = (dW @ Kp.T).norm() / (dW.norm() * Kp.norm())
    assert rel < 1e-6, rel                                        # preserved keys: the update does not see them
    base = _logits(m, seqs, pad)
    d = E.Dose(m, deltas).set(1.0)
    after = _logits(m, seqs, pad)
    moved = E.block_out(m, [pe], [-1], l, pad)
    d.restore()
    for r, sq in enumerate(seqs):                                  # real tokens (pad positions are not preserved keys)
        assert (after[r, :len(sq)] - base[r, :len(sq)]).abs().max() < 1e-5
    assert (moved - z).norm() < 0.5 * (z0 - z).norm()               # the edited key moved most of the way to z


# --------------------------------------------------------------------------------------------- GRACE
def _greedy_cached(model, prompt, n):
    """Prompt pass, then one-token continuation passes on the KV cache (the scorers' two-pass pattern)."""
    with torch.no_grad():
        ids = torch.tensor([prompt])
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
        out = [int(o.logits[0, -1].argmax())]
        for _ in range(n - 1):
            o = model(input_ids=torch.tensor([[out[-1]]]), past_key_values=o.past_key_values, use_cache=True)
            out.append(int(o.logits[0, -1].argmax()))
    return out


def test_grace_edit_locality_and_detach(tm):
    m, tok = tm
    pad = tok.pad_token_id
    layer = 15
    pe, po = _ids(tok, "The capital of Freedonia is"), _ids(tok, "A recipe for pasta needs fresh tomatoes and")
    target = _ids(tok, " Paris")
    q = E.down_inputs(m, [pe, po], [-1, -1], layer, pad)
    hp = dict(E.HP["q7"]["grace"], layer=layer, eps=float((q[0] - q[1]).norm()) / 2)
    base = _logits(m, [pe, po], pad)
    base_e, base_o = _logits(m, [pe], pad), _logits(m, [po], pad)
    assert _greedy_cached(m, pe, 1) != target
    g = E.Grace(m, hp, tok, seed=0)
    g.edit([pe], [target], log=lambda s: None)
    assert torch.equal(_logits(m, [pe], pad), base_e)                  # not attached: parent
    g.attach()
    assert _greedy_cached(m, pe, 1) == target                           # the target is the greedy answer
    assert torch.equal(_logits(m, [po], pad), base_o)                   # unrelated prompt: bitwise unchanged
    both = _logits(m, [pe, po], pad)                                    # right-padded batch, per-row query token
    assert torch.equal(both[1], base[1])
    assert torch.allclose(both[0, :len(pe)], _logits(m, [pe], pad)[0], atol=1e-5)
    assert int(both[0, len(pe) - 1].argmax()) == target[0]
    # two-pass scoring (prompt pass, then continuation passes on the KV cache) == EasyEdit's GRACE evaluation
    # (GRACE.generate: query fixed at the last prompt token, model.generate(use_cache=False)) == one pass + query_at
    two = _greedy_cached(m, pe, 3)
    with g.query_at([len(pe) - 1]):
        gen = m.generate(input_ids=torch.tensor([pe]), attention_mask=torch.ones(1, len(pe), dtype=torch.long),
                         max_new_tokens=3, do_sample=False, use_cache=False, pad_token_id=pad)[0, len(pe):].tolist()
        one = _logits(m, [pe + two[:2]], pad)[0, len(pe) - 1:]
    assert two == gen and one.argmax(-1).tolist() == two
    with torch.no_grad():
        ids = torch.tensor([pe])
        o = m(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
        c = m(input_ids=torch.tensor([two[:2]]), attention_mask=torch.ones(1, len(pe) + 2, dtype=torch.long),
              past_key_values=o.past_key_values, use_cache=True).logits[0]
    assert torch.allclose(torch.cat([o.logits[0, -1:], c]), one, atol=1e-5)
    g.detach()
    assert torch.equal(_logits(m, [pe, po], pad), base)                 # detach: parent exactly
    # cached prefix (iters 1.. rerun blocks >= layer only) == full forwards
    g2 = E.Grace(m, hp, tok, seed=0, cache_prefix=False).edit([pe], [target], log=lambda s: None)
    assert torch.allclose(g2.values, g.values, atol=1e-5, rtol=1e-5)
    assert g2.losses[0] == pytest.approx(g.losses[0], rel=1e-5, abs=1e-6)


def test_grace_codebook_rules(tm):
    m, tok = tm
    pad = tok.pad_token_id
    layer = 15
    pa, pb = _ids(tok, "The capital of Freedonia is"), _ids(tok, "The capital of Sylvania is")
    assert len(pa) == len(pb)                                           # label_match compares label-tensor means
    q = E.down_inputs(m, [pa, pb], [-1, -1], layer, pad)
    dist = float((q[0] - q[1]).norm())
    t1, t2 = _ids(tok, " Paris"), _ids(tok, " Rome")
    hp = dict(E.HP["q7"]["grace"], layer=layer, eps=dist * 0.75, n_iter=2)
    g = E.Grace(m, hp, tok).edit([pa], [t1], log=lambda s: None)
    g.edit([pb], [t2], log=lambda s: None)                              # within eps0 + eps, other label: split
    assert g.keys.shape[0] == 2
    assert g.epsilons.tolist() == pytest.approx([dist / 2 - 1e-5, dist / 2], rel=1e-5)
    g.edit([pb], [t1], log=lambda s: None)                              # nearest = key 1 (distance 0), other label
    assert g.keys.shape[0] == 3                                         # -> new key (label match is vs key 1's label)
    g3 = E.Grace(m, dict(hp, eps=dist * 0.75), tok).edit([pa], [t1], log=lambda s: None)
    g3.edit([pb], [t1], log=lambda s: None)                             # same label, farther than eps: coverage
    assert g3.keys.shape[0] == 1 and float(g3.epsilons[0]) == pytest.approx(dist, rel=1e-5)
