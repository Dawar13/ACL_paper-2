"""Tests for xl/study/geometry.py (agent C): math against reference values on toy data, then the whole run_G and
lape_sets on a tiny random Qwen2 model (3 languages x 5 sentences, CPU) and the laptop post-hoc on its outputs.

Run: python -m pytest -q tests/study/test_geometry.py
"""
import csv
import json
import math
import os

import numpy as np
import pytest
import torch

from xl.study import geometry as G
from xl.study.common import TimeUp

TINY = "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad/tinyq"


# ------------------------------------------------------------------------------------------- CKA
def _cka_reference(X, Y):
    """Kornblith et al. 2019, HSIC form with the centring matrix H on linear kernels."""
    n = X.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    K, L = X @ X.T, Y @ Y.T
    hsic = lambda A, B: np.trace(A @ H @ B @ H)
    return hsic(K, L) / math.sqrt(hsic(K, K) * hsic(L, L))


def test_cka_identity_invariance_and_reference():
    rng = np.random.RandomState(0)
    X = rng.randn(40, 12)
    Y = X @ rng.randn(12, 12) + 0.5 * rng.randn(40, 12)
    assert G.linear_cka(X, X) == pytest.approx(1.0, abs=1e-12)
    Q, _ = np.linalg.qr(rng.randn(12, 12))
    assert G.linear_cka(X, X @ Q) == pytest.approx(1.0, abs=1e-10)               # orthogonal transform
    assert G.linear_cka(X, 3.7 * X + 2.0) == pytest.approx(1.0, abs=1e-10)       # isotropic scale + translation
    assert G.linear_cka(X, Y) == pytest.approx(_cka_reference(X, Y), abs=1e-10)
    assert G.linear_cka(X, rng.randn(40, 12)) < 0.6


def test_cka_matrix_matches_pairwise():
    rng = np.random.RandomState(1)
    Xs = rng.randn(4, 15, 30)                                                       # n < d, as with 300 x 3584
    Xs[1] = Xs[0] @ np.linalg.qr(rng.randn(30, 30))[0]
    M = G.cka_matrix(torch.tensor(Xs)).numpy()
    for a in range(4):
        for b in range(4):
            assert M[a, b] == pytest.approx(G.linear_cka(Xs[a], Xs[b]), abs=1e-9)
    assert M[0, 1] == pytest.approx(1.0, abs=1e-9)


# ------------------------------------------------------------------------------------------- LDA
def test_lda_matches_sklearn_and_fisher():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    rng = np.random.RandomState(2)
    K, d, n = 4, 6, 200
    means = rng.randn(K, d) * 3
    A = rng.randn(d, d)
    X = np.concatenate([means[k] + rng.randn(n, d) @ A for k in range(K)])
    y = np.repeat(np.arange(K), n)
    r = G.lda_fit(torch.tensor(X), torch.tensor(y), K, en=0, ridge=1e-10)
    # share = tr(S_B) / tr(S_T)
    mu = X.mean(0)
    sb = sum(n * np.sum((X[y == k].mean(0) - mu) ** 2) for k in range(K))
    assert r["share"] == pytest.approx(sb / np.sum((X - mu) ** 2), rel=1e-9)
    assert G.variance_share(torch.tensor(X), torch.tensor(y), K) == pytest.approx(r["share"], rel=1e-9)
    sk = LinearDiscriminantAnalysis(solver="eigen").fit(X, y)
    W = sk.scalings_[:, :K - 1]
    dirs = r["dirs"].double().numpy()
    for j in range(K - 1):
        w = W[:, j] / np.linalg.norm(W[:, j])
        assert abs(float(w @ dirs[j])) == pytest.approx(1.0, abs=1e-4)
    ev = r["eig"].double().numpy()
    assert ev / ev.sum() == pytest.approx(sk.explained_variance_ratio_[:K - 1], abs=1e-4)
    # EN-vs-X = S_W^-1 (mu_X - mu_EN)
    Sw = sum((X[y == k] - X[y == k].mean(0)).T @ (X[y == k] - X[y == k].mean(0)) for k in range(K))
    for k in range(1, K):
        v = np.linalg.solve(Sw, X[y == k].mean(0) - X[y == 0].mean(0))
        assert float(v / np.linalg.norm(v) @ r["en_vs"][k].double().numpy()) == pytest.approx(1.0, abs=1e-4)
    assert float(r["en_vs"][0].abs().sum()) == 0.0


# ------------------------------------------------------------------------------------------- Mantel
def _dmat(rng, n):
    P = rng.randn(n, 3)
    return np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))


def test_mantel_identical_and_bruteforce():
    rng = np.random.RandomState(3)
    D = _dmat(rng, 12)
    m = G.mantel(D, D, perms=999, seed=7)
    assert m["r"] == pytest.approx(1.0, abs=1e-12)
    assert m["p"] == pytest.approx(1 / 1000)
    E = D + 0.8 * _dmat(rng, 12)
    m = G.mantel(D, E, perms=500, seed=11)
    iu = np.triu_indices(12, 1)
    assert m["r"] == pytest.approx(np.corrcoef(D[iu], E[iu])[0, 1], abs=1e-12)
    r_rng = np.random.RandomState(11)
    rp = []
    for _ in range(500):
        p = r_rng.permutation(12)
        rp.append(np.corrcoef(D[iu], E[p][:, p][iu])[0, 1])
    assert m["p"] == pytest.approx((1 + np.sum(np.array(rp) >= m["r"] - 1e-12)) / 501)
    lay = G.mantel_layers(np.stack([D, E]), E, perms=500, seed=11)
    assert lay[1]["r"] == pytest.approx(1.0) and lay[0]["r"] == pytest.approx(m["r"])


def test_partial_mantel_is_residual_correlation():
    rng = np.random.RandomState(4)
    A, B, Cc = _dmat(rng, 10), _dmat(rng, 10), _dmat(rng, 10)
    A = A + 0.5 * Cc
    B = B + 0.7 * Cc
    iu = np.triu_indices(10, 1)
    a, b, c = A[iu], B[iu], Cc[iu]
    res = lambda v: v - np.polyval(np.polyfit(c, v, 1), c)
    want = np.corrcoef(res(a), res(b))[0, 1]
    got = G.partial_mantel_layers(A[None], B, Cc, perms=200, seed=5)[0]
    assert got["r"] == pytest.approx(want, abs=1e-10)
    assert 0 < got["p"] <= 1


def test_pairs_spearman_tree():
    from scipy.stats import spearmanr
    D = np.array([[0, 1, 5, 6], [1, 0, 5, 6], [5, 5, 0, 2], [6, 6, 2, 0]], dtype=float)
    pp = G.pair_percentiles(D, ["a", "b", "c", "d"], [("a", "b"), ("c", "d", "a")])
    assert pp["a|b"]["rank"] == 1 and pp["a|b"]["pct"] == 0.0
    assert pp["c|d"]["rank"] == 2 and pp["c|a"]["d"] == 5
    nw = G.upgma_newick(D, ["a", "b", "c", "d"])
    assert nw.endswith(";") and ("(a:" in nw and "b:" in nw)
    assert ("(a:0.500000,b:0.500000)" in nw or "(b:0.500000,a:0.500000)" in nw)
    x, y = np.array([1, 2, 2, 5, 7, 3.0]), np.array([2, 1, 4, 4, 9, 0.0])
    assert G.spearman(x, y) == pytest.approx(spearmanr(x, y).correlation, abs=1e-12)


# ------------------------------------------------------------------------------------------- G1 pieces
def test_g1_metrics_bridge_crossover():
    rng = np.random.RandomState(6)
    E = torch.nn.functional.normalize(torch.tensor(rng.randn(8, 5)), dim=-1)
    U = torch.stack([E, E, torch.nn.functional.normalize(torch.tensor(rng.randn(8, 5)), dim=-1)])
    m = G.g1_metrics(U, 0)
    assert float(m["s_meaning"][1]) == pytest.approx(1.0)
    assert float(m["retrieval"][1]) == 1.0
    s = E.sum(0)
    assert float(m["s_language"][0]) == pytest.approx(float((s @ s - 8) / (8 * 7)))
    b = G.bridge([0.1, 0.5, 0.9, 1.0, 0.85, 0.3])
    assert b["layers"] == [2, 3, 4] and (b["entry"], b["exit"], b["peak"]) == (2, 4, 3)
    assert b["width"] == pytest.approx(0.5)
    assert G.crossover([0.1, 0.5, 0.6], [0.2, 0.4, 0.6]) == [1]
    assert G.mid_third(28) == list(range(10, 19)) and G.depth_layer(28, 0.9) == 25


def test_probe_and_control():
    rng = np.random.RandomState(8)
    L, n, d = 4, 30, 10
    X = np.concatenate([rng.randn(n, d) + 4 * rng.randn(1, d) for _ in range(L)])
    y = np.repeat(np.arange(L), n)
    f = G.strat_folds(y)
    assert all(np.bincount(f[y == k]).tolist() == [6] * 5 for k in range(L))
    assert G.probe_cv(torch.tensor(X, dtype=torch.float32), y, f, L) > 0.95
    ctrl = G.control_labels(np.tile(np.arange(n), L), L)
    assert len(set(ctrl[:n])) > 1 and (ctrl[:n] == ctrl[n:2 * n]).all()       # one class per type, in every language
    acc = G.probe_cv(torch.tensor(X, dtype=torch.float32), ctrl, f, L)
    assert acc < 0.6


def test_logreg_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.RandomState(9)
    X = rng.randn(120, 6)
    y = (X @ rng.randn(6, 3) + 0.8 * rng.randn(120, 3)).argmax(1)
    ref = LogisticRegression(C=1.0, max_iter=5000, tol=1e-10).fit(X, y)
    W, b = G.logreg_fit(torch.tensor(X, dtype=torch.float32), torch.tensor(y), 3, max_iter=500)
    p = torch.softmax(torch.tensor(X, dtype=torch.float32) @ W + b, -1).numpy()
    assert np.abs(p - ref.predict_proba(X)).max() < 2e-3


# ------------------------------------------------------------------------------------------- LAPE
def _identify_reference(over_zero, n, top_rate=0.01, filter_rate=0.95, activation_bar_ratio=0.95):
    """Their identify.py activation(), verbatim apart from returning instead of saving."""
    num_layers, intermediate_size, lang_num = over_zero.size()
    activation_probs = over_zero / n
    normed_activation_probs = activation_probs / activation_probs.sum(dim=-1, keepdim=True)
    normed_activation_probs[torch.isnan(normed_activation_probs)] = 0
    log_probs = torch.where(normed_activation_probs > 0, normed_activation_probs.log(), 0)
    entropy = -torch.sum(normed_activation_probs * log_probs, dim=-1)
    flattened_probs = activation_probs.flatten()
    top_prob_value = flattened_probs.kthvalue(round(len(flattened_probs) * filter_rate)).values.item()
    top_position = (activation_probs > top_prob_value).sum(dim=-1)
    entropy[top_position == 0] = torch.inf
    flattened_entropy = entropy.flatten()
    top_entropy_value = round(len(flattened_entropy) * top_rate)
    _, index = flattened_entropy.topk(top_entropy_value, largest=False)
    row_index = index // entropy.size(1)
    col_index = index % entropy.size(1)
    selected_probs = activation_probs[row_index, col_index]
    selected_probs = selected_probs.transpose(0, 1)
    activation_bar = flattened_probs.kthvalue(round(len(flattened_probs) * activation_bar_ratio)).values.item()
    lang, indice = torch.where(selected_probs > activation_bar)
    merged_index = torch.stack((row_index, col_index), dim=-1)
    final_indice = []
    for _, index in enumerate(indice.split(torch.bincount(lang).tolist())):
        lang_index = [tuple(row.tolist()) for row in merged_index[index]]
        lang_index.sort()
        layer_index = [[] for _ in range(num_layers)]
        for l, h in lang_index:
            layer_index[l].append(h)
        final_indice.append(layer_index)
    return final_indice


def test_lape_identify_matches_their_code():
    g = torch.Generator().manual_seed(0)
    nb, dff, L = 3, 400, 4
    n = torch.tensor([1000.0, 1200.0, 900.0, 1100.0])
    base = torch.rand((nb, dff, 1), generator=g) * 0.5
    spec = (torch.rand((nb, dff, L), generator=g) < 0.05).float() * torch.rand((nb, dff, L), generator=g)
    oz = torch.round((base + spec).clamp(max=1) * n)
    ref = _identify_reference(oz.clone(), n)
    got = G.lape_identify(oz.clone(), n, ["a", "b", "c", "d"])
    assert len(ref) == L and got["n_selected"] == round(nb * dff * 0.01)
    for li, lang in enumerate(["a", "b", "c", "d"]):
        mine = [got["sets"][lang].get(l, []) for l in range(nb)]
        assert mine == ref[li]
    # a planted language-specific neuron is found for its language only
    oz = torch.full((2, 100, 3), 300.0)
    oz[0, 7] = torch.tensor([950.0, 5.0, 5.0])
    oz[1, 3] = torch.tensor([5.0, 5.0, 990.0])
    s = G.lape_identify(oz, torch.tensor([1000.0, 1000.0, 1000.0]), ["x", "y", "z"])["sets"]
    assert s["x"] == {0: [7]} and s["z"] == {1: [3]} and s["y"] == {}


# ------------------------------------------------------------------------------------------- tokens (G3 rule)
@pytest.fixture(scope="module")
def tiny():
    if not os.path.isdir(TINY):
        pytest.skip("tiny model missing")
    from xl.modeling import load_model, load_tokenizer
    tok = load_tokenizer(TINY)
    return load_model(TINY).eval(), tok


def test_vocab_token_sets(tiny):
    _, tok = tiny
    V = G.Vocab(tok)
    assert V.bytelevel
    one = tok(" house", add_special_tokens=False)["input_ids"]
    assert len(one) == 1 and V.id(" house") == one[0] and V.single("house")
    ts = G.token_set(V, "house", "en")
    assert one[0] in ts and V.id("h") in ts
    zh = G.token_set(V, "书", "zh")
    assert V.first_byte_id("书") in zh                                   # their unicode-prefix token
    assert not V.single("कितकिताबबबब")


# ------------------------------------------------------------------------------------------- whole run on the tiny model
SENTS = {
    "eng_Latn": ["The cat sleeps on the warm roof.", "We bought fresh bread this morning.",
                 "The river flows to the sea.", "My brother plays football on Sundays.", "It rained all night long."],
    "deu_Latn": ["Die Katze schläft auf dem warmen Dach.", "Wir haben heute Morgen frisches Brot gekauft.",
                 "Der Fluss fließt ins Meer.", "Mein Bruder spielt sonntags Fußball.", "Es hat die ganze Nacht geregnet."],
    "rus_Cyrl": ["Кошка спит на тёплой крыше.", "Сегодня утром мы купили свежий хлеб.", "Река течёт в море.",
                 "Мой брат играет в футбол по воскресеньям.", "Всю ночь шёл дождь."],
}
WORDS = [("water", {"de": "Wasser", "fr": "eau", "ru": "вода", "zh": "水", "en": "water"}),
         ("house", {"de": "Haus", "fr": "maison", "ru": "дом", "zh": "房", "en": "house"}),
         ("book", {"de": "Buch", "fr": "livre", "ru": "книга", "zh": "书", "en": "book"}),
         ("sun", {"de": "Sonne", "fr": "soleil", "ru": "солнце", "zh": "日", "en": "sun"}),
         ("hand", {"de": "Hand", "fr": "main", "ru": "рука", "zh": "手", "en": "hand"}),
         ("day", {"de": "Tag", "fr": "jour", "ru": "день", "zh": "天", "en": "day"}),
         ("year", {"de": "Jahr", "fr": "an", "ru": "год", "zh": "年", "en": "year"}),
         ("time", {"de": "Zeit", "fr": "temps", "ru": "время", "zh": "时", "en": "time"}),
         ("word", {"de": "Wort", "fr": "mot", "ru": "слово", "zh": "字", "en": "word"}),
         ("night", {"de": "Nacht", "fr": "nuit", "ru": "ночь", "zh": "夜", "en": "night"}),
         ("city", {"de": "Stadt", "fr": "ville", "ru": "город", "zh": "城", "en": "city"}),
         ("world", {"de": "Welt", "fr": "monde", "ru": "мир", "zh": "世", "en": "world"})]
ANS = {"de": "Antwort", "fr": "Réponse", "ru": "Ответ", "zh": "答案", "en": "Answer"}


def _write_wendler(d):
    os.makedirs(d, exist_ok=True)
    for l in G.WENDLER_LANGS:
        with open(os.path.join(d, f"{l}_clean.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["lang", "word_original", "word_translation", "blank_prompt_original",
                        "blank_prompt_translation", "blank_prompt_translation_masked"])
            for en, tr in WORDS:
                sep = "：" if l == "zh" else ":"
                w.writerow([l, en, tr[l], f'A "{en}". Answer: "{en}".', f'"{tr[l]}" ... {ANS[l]}{sep} "{tr[l]}".',
                            f'"___" ... {ANS[l]}{sep} "{tr[l]}".'])


@pytest.fixture(scope="module")
def run(tiny, tmp_path_factory):
    from xl.study.assets import load_assets
    m, tok = tiny
    out = str(tmp_path_factory.mktemp("geo"))
    wdir = os.path.join(out, "wendler_src")
    _write_wendler(wdir)
    logs = []
    S = {"m": m, "tok": tok, "pad": tok.pad_token_id, "out": out, "key": "tinyq", "log": logs.append,
         "left": lambda: 999.0, "flores": {"dev": SENTS}, "A": load_assets()}
    r = G.run_G(S, langs=list(SENTS), n_sent=5, g5_langs=["de", "ru"], g5_relations=["logo_color", "founding_year"],
                g3_dirs=[wdir])
    lp = G.lape_sets(S, langs=("en", "de", "ru"))
    return S, r, lp, out


def test_run_G_tiny(run):
    S, r, _, out = run
    assert set(r) >= {"G1", "G2", "G3", "G4", "G5", "files", "flores"}
    json.dumps(r)                                                       # JSON-able
    nb = r["flores"]["nb"]
    assert nb == 8 and r["flores"]["n_sent"] == 5
    g1 = r["G1"]
    assert set(g1["mean_raw"]["bridge"]) == {"deu_Latn", "rus_Cyrl"}
    assert len(g1["mean_raw"]["curves"]["retrieval"]["deu_Latn"]) == nb
    assert g1["mean_raw"]["curves"]["s_meaning"]["eng_Latn"][0] == pytest.approx(1.0, abs=1e-4)
    assert len(g1["probe"]["mean"]["acc"]) == nb and 0 <= g1["bridge_peak_layer"] < nb
    assert set(r["G2"]["tree_layers"]) == {"d25", "peak", "d90"}
    for f in ("g1", "g2", "centroids", "lda"):
        assert os.path.exists(os.path.join(out, r["files"][f]))
    z = np.load(os.path.join(out, "G", "g2_distances.npz"))
    assert z["cka_mean"].shape == (nb, 3, 3) and np.allclose(np.diagonal(z["cka_mean"], axis1=1, axis2=2), 0, atol=1e-6)
    lda = torch.load(os.path.join(out, "G", "lda.pt"), weights_only=False)
    assert lda["dirs"].shape == (nb, 2, 64) and lda["en_vs"].shape == (nb, 3, 64)
    from xl.study.mech import _lda_basis, load_centroids, load_lape
    assert _lda_basis(lda, 3, 64).shape == (64, 2)
    assert len(r["G4"]["share_mean"]) == nb
    t = r["G3"]["tasks"]
    assert "not_run" in t["tr:tr-fr"]
    assert t["tr:fr-de"]["n"] >= 1 and len(t["tr:fr-de"]["curve"]["zh"]) == nb
    assert t["cloze:zh"]["n"] >= 1 and not t["cloze:zh"]["no_en_zh"] and t["cloze:de"]["no_en_zh"]
    g5 = r["G5"]
    assert set(g5["by_lang"]) == {"de", "ru"} and len(g5["by_lang"]["de"]["top1_last"]) == nb
    assert all(0 <= it["jaccard"] <= 1 and it["n_tok"] >= 1 for it in g5["items"])
    cen = load_centroids(os.path.join(out, "G", "centroids_g5e.pt"))
    assert set(cen) == {"logo_color", "founding_year"} and cen["logo_color"]["C"].shape[:2] == (nb, 8)
    assert os.path.exists(os.path.join(out, "G", "summary.json"))


def test_lape_sets_tiny(run):
    S, _, lp, out = run
    assert lp["langs"] == ["en", "de", "ru"] and lp["n_selected"] == round(8 * 128 * 0.01)
    assert all(len(h) == 8 for h in lp["hist"].values())
    from xl.study.mech import load_lape
    sets = load_lape(os.path.join(out, "G", "lape_sets.json"))
    assert set(sets) == {"en", "de", "ru"}
    assert sum(len(v) for v in sets["ru"].values()) == lp["size"]["ru"]


def test_posthoc_on_saved(run):
    _, r, _, out = run
    g = G.load_g(os.path.join(out, "G"))
    rng = np.random.RandomState(0)
    langs = list(SENTS)
    sym = lambda M: (M + M.T) / 2 * (1 - np.eye(3))
    l2v = {"langs": langs, "distances": {k: sym(rng.rand(3, 3)).tolist() for k in
                                         ("genetic", "syntactic", "phonological", "geographic")},
           "same_script": [[1, 1, 0], [1, 1, 0], [0, 0, 1]]}
    post = G.posthoc_model(g, l2v, perms=99, pairs=[("deu_Latn", "rus_Cyrl")])
    nb = r["flores"]["nb"]
    assert len(post["mantel"]["cka_mean"]["genetic"]) == nb
    assert len(post["partial"]["cen_mean"]["family|script"]) == nb
    assert post["pairs"]["cka_mean"][0]["deu_Latn|rus_Cyrl"]["rank"] >= 1
    assert post["trees"]["cka_mean@peak"].endswith(";")
    h = G.h14({"q7": post, "l8": post})
    assert set(h["models"]) == {"q7", "l8"} and "p_holm" in h["models"]["q7"]
    h_12 = G.h12(g, g)
    assert h_12["diff"] == pytest.approx(0.0) and "cloze:de" in h_12["tasks"]
    h_17 = G.h17({"q7": g}, {"q7": {"de": 0.4, "ru": 0.2}})
    assert "not_run" in h_17                                            # only 2 points
    gs = {"q7": g, "l8": g}
    h_17 = G.h17(gs, {"q7": {"de": 0.4, "ru": 0.2}, "l8": {"de": 0.5, "ru": 0.1}})
    widths = {p_["width"] for p_ in h_17["points"]}
    assert h_17["n_points"] == 4
    assert (-1 <= h_17["rho"] <= 1) or (len(widths) == 1 and math.isnan(h_17["rho"]))   # tiny model: constant widths


def test_run_G_time_up(tiny, tmp_path):
    m, tok = tiny
    S = {"m": m, "tok": tok, "pad": tok.pad_token_id, "out": str(tmp_path), "key": "tinyq", "left": lambda: 0.5,
         "flores": {"dev": SENTS}}
    with pytest.raises(TimeUp):
        G.run_G(S, parts=("G1", "G2"), langs=list(SENTS), n_sent=5)
    s = json.load(open(os.path.join(tmp_path, "G", "summary.json"), encoding="utf-8"))
    assert s["G124"] == {"not_run": "time"}


def test_sink_excluded_regression():
    """31 Dec bug fix: Qwen has no BOS, so its first word is the attention sink and dominated the mean state
    (retrieval 0.07 from block 3 on Qwen-7B). Position 0 is left out of the mean; with a BOS nothing changes."""
    from xl.study.geometry import sink_excluded
    assert sink_excluded([[1, 1, 1], [0, 1, 1], [1], [0, 1]]) == [[0, 1, 1], [0, 1, 1], [1], [0, 1]]


def test_sink_excluded_with_tokenizers():
    import os
    from transformers import AutoTokenizer
    from xl.study.geometry import sink_excluded, special_masks
    q = os.environ.get("TINYQ", "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad/tinyq")
    tok = AutoTokenizer.from_pretrained(q)
    ids, masks = special_masks(tok, ["The cat sat on the mat."])
    assert masks[0][0] == 1                      # Qwen: no BOS, the first word is position 0
    assert sink_excluded(masks)[0][0] == 0 and sum(sink_excluded(masks)[0]) == sum(masks[0]) - 1
