"""Tests for v5 D3 in xl/study/geometry.py: silhouettes and PCA against sklearn, kNN purity, the 4 layers, crossovers,
nearest-language tables, the lazy UMAP import, the save guard, and run_D3 on the tiny random Qwen2 model (CPU),
cross-checked against Part G's own outputs on the same capture."""
import inspect
import json
import math
import os
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from xl.study import geometry as G  # noqa: E402
from xl.study import langs as LG  # noqa: E402
from xl.study.common import TimeUp  # noqa: E402

TINY = os.environ.get("TINYQ", "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad/tinyq")
SENTS = {
    "eng_Latn": ["The cat sleeps on the warm roof.", "We bought fresh bread this morning.",
                 "The river flows to the sea.", "My brother plays football on Sundays.", "It rained all night long."],
    "deu_Latn": ["Die Katze schläft auf dem warmen Dach.", "Wir haben heute Morgen frisches Brot gekauft.",
                 "Der Fluss fließt ins Meer.", "Mein Bruder spielt sonntags Fußball.", "Es hat die ganze Nacht geregnet."],
    "rus_Cyrl": ["Кошка спит на тёплой крыше.", "Сегодня утром мы купили свежий хлеб.", "Река течёт в море.",
                 "Мой брат играет в футбол по воскресеньям.", "Всю ночь шёл дождь."],
}


def _unit(X):
    return F.normalize(torch.as_tensor(np.asarray(X, dtype=float)), dim=-1)


def _ring(angles):
    a = np.asarray(angles, dtype=float)
    return _unit(np.stack([np.cos(a), np.sin(a)], 1))


class _FakeUMAP:
    """Stands in for umap.UMAP on the laptop (umap-learn is a VM package): records its arguments, returns PCA."""
    calls = []

    def __init__(self, **kw):
        _FakeUMAP.calls.append(kw)

    def fit_transform(self, X):
        return G.pca_2d(X)[0] * 2.0


def _fake_umap_module():
    m = types.ModuleType("umap")
    m.UMAP = _FakeUMAP
    m.__version__ = "fake"
    return m


# ------------------------------------------------------------------------------------------- borrowed math
def test_silhouette_matches_sklearn():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.RandomState(0)
    X = rng.randn(60, 8) + np.repeat(rng.randn(5, 8) * 2, 12, axis=0) + 3.0
    y1, y2 = np.repeat(np.arange(5), 12), np.tile(np.arange(12), 5)
    y3 = y1.copy()
    y3[0] = 99                                                            # a singleton cluster scores 0
    Xc = X - X.mean(0)
    got = G.silhouette_samples_t(_unit(Xc), [y1, y2, y3], chunk=7)        # several labelings, chunked rows
    for g, y in zip(got, (y1, y2, y3)):
        assert np.allclose(g.numpy(), skm.silhouette_samples(Xc, y, metric="cosine"), atol=1e-10)
    assert got[2][0].item() == 0.0
    assert G.silhouette_t(_unit(Xc), y1) == pytest.approx(skm.silhouette_score(Xc, y1, metric="cosine"), abs=1e-12)
    lab = np.array(["b", "a"] * 30)                                       # any label type
    assert np.allclose(G.silhouette_samples_t(_unit(Xc), [lab])[0].numpy(),
                       skm.silhouette_samples(Xc, lab, metric="cosine"), atol=1e-10)


def test_knn_purity_by_hand():
    #            A     A     A     B     B     B     C
    Z = _ring([0.0, 0.1, 3.05, 3.0, 3.12, 3.25, 1.5])
    y = ["A", "A", "A", "B", "B", "B", "C"]
    p = G.knn_purity_t(Z, y).numpy()
    assert np.allclose(p[:6], [0.5, 0.5, 0.0, 0.5, 0.5, 0.5]) and math.isnan(p[6])
    p2 = G.knn_purity_t(_ring([0.0, 0.1, 0.2, 3.0, 3.1, 3.2]), [0, 0, 0, 1, 1, 1]).numpy()
    assert np.allclose(p2, 1.0)


def test_pca_matches_sklearn_up_to_sign():
    skd = pytest.importorskip("sklearn.decomposition")
    rng = np.random.RandomState(1)
    X = rng.randn(30, 12) * np.linspace(3, 0.1, 12)
    P, evr = G.pca_2d(X)
    ref = skd.PCA(2).fit(X)
    R = ref.transform(X)
    for j in range(2):
        assert np.allclose(P[:, j], R[:, j], atol=1e-4) or np.allclose(P[:, j], -R[:, j], atol=1e-4)
        assert P[int(np.argmax(np.abs(P[:, j]))), j] > 0                  # the sign rule
    assert np.allclose(evr, ref.explained_variance_ratio_, atol=1e-10)


def test_d3_layers_and_crossovers():
    r = [0.1, 0.2, 0.5, 0.9, 1.0, 0.85, 0.3, 0.1, 0.05, 0.0]
    assert G.d3_layers(10, r) == {"d10": 1, "entry": 3, "peak": 4, "d90": 9}
    assert G.d3_layers(10, r)["peak"] == G.bridge(r)["peak"] == int(np.argmax(r))     # Part G's bridge output
    q7 = G.d3_layers(28, [0.0] * 7 + [0.5] * 7 + [0.6] + [0.5] * 8 + [0.0] * 5)
    assert (q7["d10"], q7["entry"], q7["peak"], q7["d90"]) == (3, 7, 14, 25)
    assert (G.depth_layer(32, 0.1), G.depth_layer(32, 0.9), G.depth_layer(48, 0.9)) == (3, 29, 43)
    c = G.d3_crossovers([0, .2, .5, .6, .3, .1], [.5, .4, .3, .2, .4, .6])
    assert c == {"meaning_over": 2, "language_back": 4, "meaning_layers": [2, 3]}
    assert G.d3_crossovers([0, 0], [1, 1]) == {"meaning_over": None, "language_back": None, "meaning_layers": []}
    assert G.d3_crossovers([0, 1, 1], [1, 0, 0])["language_back"] is None


def test_family_order():
    assert G.family_order(LG.MAP35)[0] == list(LG.MAP35)                  # MAP35 is already in family blocks
    order, fam = G.family_order(["rus_Cyrl", "xyz_Latn", "eng_Latn"])
    assert order == ["eng_Latn", "rus_Cyrl", "xyz_Latn"] and fam == ["Germanic and Romance", "Slavic", "unknown"]


def test_nearest_languages_and_natural_pairs():
    langs = ["eng_Latn", "hin_Deva", "urd_Arab", "tur_Latn", "azj_Latn", "kaz_Cyrl"]
    D = np.full((2, 6, 6), 0.9)
    for l in range(2):
        np.fill_diagonal(D[l], 0)

    def put(l, a, b, d):
        i, j = langs.index(a), langs.index(b)
        D[l, i, j] = D[l, j, i] = d
    put(0, "hin_Deva", "urd_Arab", 0.1)
    put(0, "tur_Latn", "azj_Latn", 0.2)
    put(1, "hin_Deva", "eng_Latn", 0.1)
    put(1, "hin_Deva", "urd_Arab", 0.3)
    out = G.nearest_languages(D, langs)
    assert out["nearest"]["hin_Deva"] == ["urd_Arab", "eng_Latn"]
    assert out["nearest"]["urd_Arab"] == ["hin_Deva", "hin_Deva"]
    p = out["pairs"]["hin_Deva|urd_Arab"]
    assert p["mutual_nearest"] == [True, False] and p["rank_ab"] == [1, 2] and p["rank_ba"] == [1, 1]
    assert p["note"] == LG.PAIR_NOTES[("hin_Deva", "urd_Arab")]
    assert {"tur_Latn|azj_Latn", "tur_Latn|kaz_Cyrl", "azj_Latn|kaz_Cyrl"} <= set(out["pairs"])
    assert out["nearest_is_partner"]["hin_Deva"] == [True, False] and "eng_Latn" not in out["nearest_is_partner"]
    assert "srp_Cyrl|hrv_Latn" not in out["pairs"]                         # absent languages are skipped
    json.dumps(out)


# ------------------------------------------------------------------------------------------- UMAP and guards
def test_umap_missing_names_the_pip_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)                       # import umap -> ImportError
    with pytest.raises(ImportError, match="pip install umap-learn"):
        G._umap()
    with pytest.raises(ImportError, match="umap-learn"):
        G.run_D3({})                                                     # checked before anything else
    assert G.UMAP_PIP.startswith("umap-learn==")


def test_umap_2d_arguments(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", _fake_umap_module())
    _FakeUMAP.calls.clear()
    X = np.random.RandomState(0).randn(40, 6)
    Y, p = G.umap_2d(_unit(X), seed=7)
    assert Y.shape == (40, 2) and Y.dtype == np.float32
    assert _FakeUMAP.calls[-1] == {"n_neighbors": 15, "n_components": 2, "min_dist": 0.1, "metric": "cosine",
                                   "random_state": 7, "n_jobs": 1}
    assert p["umap_version"] == "fake"
    G.umap_2d(_unit(X[:6]))
    assert _FakeUMAP.calls[-1]["n_neighbors"] == 5                       # tiny inputs only


def test_real_umap_signature_and_determinism():
    umap = pytest.importorskip("umap")
    names = set(inspect.signature(umap.UMAP.__init__).parameters)
    assert {"n_neighbors", "n_components", "min_dist", "metric", "random_state", "n_jobs"} <= names
    X = _unit(np.random.RandomState(0).randn(60, 16))
    a, p = G.umap_2d(X, seed=3)
    b, _ = G.umap_2d(X, seed=3)
    assert a.shape == (60, 2) and np.array_equal(a, b)
    if "compatibility_layout" in names:                                  # umap-learn 0.6: the classic pipeline
        assert p["compatibility_layout"] is True


def test_save_guard_refuses_large_arrays(tmp_path):
    with pytest.raises(ValueError, match="plot-ready"):
        G._save_npz(str(tmp_path / "x.npz"), states=np.zeros(G.D3_MAX_SAVE + 1, dtype=np.float32))


def test_word_items_from_the_answer_pools():
    from xl.study.assets import load_assets
    A = load_assets()
    items = G.d3_word_items(A, ["en", "de", "as"])
    keys = {it["key"] for it in items}
    assert {k.split(":")[0] for k in keys} == {"countries", "cities", "years", "sports", "colors", "animals"}
    by = {}
    for it in items:
        by.setdefault(it["key"], []).append(it)
    assert all(len(v) >= 2 for v in by.values())
    assert all(it["same_all"] for it in by["years:1987"])                # digits: one string everywhere
    assert by["cities:Paris"][0]["lang"] == "en" and by["cities:Paris"][1]["same_as_en"]   # de "Paris"
    assert not by["cities:Paris"][0]["same_all"]                          # as has its own spelling
    red = {it["lang"] for it in by["colors:red"]}
    assert red == {"en", "de"}                                            # no as label for red: left out there


# ------------------------------------------------------------------------------------------- whole run (tiny model)
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    if not os.path.isdir(TINY):
        pytest.skip("tiny model missing")
    from xl.modeling import load_model, load_tokenizer
    from xl.study.assets import load_assets
    tok = load_tokenizer(TINY)
    m = load_model(TINY).eval()
    out = str(tmp_path_factory.mktemp("d3"))
    logs = []
    S = {"m": m, "tok": tok, "pad": tok.pad_token_id, "out": out, "key": "tinyq", "log": logs.append,
         "left": lambda: 999.0, "flores": {"dev": SENTS}, "A": load_assets()}
    g = G.run_G(S, parts=("G1", "G2"), langs=list(SENTS), n_sent=5)
    saved = sys.modules.get("umap")
    sys.modules["umap"] = _fake_umap_module()
    try:
        r = G.run_D3(S, langs=list(SENTS), n_sent=5, word_langs=("en", "de", "ru"))
    finally:
        if saved is None:
            sys.modules.pop("umap", None)
        else:
            sys.modules["umap"] = saved
    return S, g, r, out, logs


def test_run_D3_tiny_outputs(run):
    S, g, r, out, _ = run
    json.dumps(r)
    fl = r["flores"]
    nb = fl["nb"]
    assert nb == 8 and fl["n_sent"] == 5 and fl["langs"] == ["eng_Latn", "deu_Latn", "rus_Cyrl"]
    assert set(fl["layers"]) == {"d10", "entry", "peak", "d90"}
    assert fl["layers"]["peak"] == g["G1"]["bridge_peak_layer"] and fl["partg_agrees"] is True
    assert fl["layers"]["d10"] == G.depth_layer(8, 0.1) and fl["layers"]["d90"] == G.depth_layer(8, 0.9)
    for st in ("mean", "last"):
        for k in ("language", "meaning"):
            assert len(fl["silhouette"][st][k]) == nb and all(-1 <= x <= 1 for x in fl["silhouette"][st][k])
        assert set(fl["silhouette"][st]["crossover"]) == {"meaning_over", "language_back", "meaning_layers"}
    assert set(fl["nearest"]["nearest"]) == set(SENTS) and fl["nearest"]["pairs"] == {}
    assert all(t.endswith(";") for t in fl["trees"].values())
    files = set(os.listdir(os.path.join(out, "D3")))
    assert files == {"d3_summary.json", "d3_flores.npz", "d3_flores_2d.npz", "d3_words.npz"}
    assert sum(r["files"].values()) < 1_000_000


def test_run_D3_matches_part_g(run):
    """Same capture code, same numbers: D3's retrieval and CKA equal Part G's G1 and G2 arrays."""
    _, _, r, out, _ = run
    d3 = G.load_d3(os.path.join(out, "D3"))
    g1 = np.load(os.path.join(out, "G", "g1_curves.npz"))
    g2 = np.load(os.path.join(out, "G", "g2_distances.npz"))
    assert list(g1["langs"]) == d3["flores"]["langs"].tolist()            # family order = input order here
    assert np.allclose(d3["flores"]["retrieval"], g1["mean_raw_retrieval"], atol=1e-6)
    assert np.allclose(d3["flores"]["cka_mean"], g2["cka_mean"], atol=1e-5)
    assert np.allclose(np.diagonal(d3["flores"]["cka_mean"], axis1=1, axis2=2), 0, atol=1e-5)


def test_run_D3_maps_and_words(run):
    S, _, r, out, _ = run
    d3 = G.load_d3(os.path.join(out, "D3"))
    f2 = d3["flores_2d"]
    assert f2["pca"].shape == (4, 15, 2) and f2["umap"].shape == (4, 15, 2) and np.isfinite(f2["umap"]).all()
    assert f2["layer_names"].tolist() == ["d10", "entry", "peak", "d90"]
    assert f2["lang"].tolist() == ["eng_Latn"] * 5 + ["deu_Latn"] * 5 + ["rus_Cyrl"] * 5
    assert f2["family"].tolist()[5] == "Germanic and Romance" and f2["sent"].tolist()[:6] == [0, 1, 2, 3, 4, 0]
    assert f2["script"].tolist()[-1] == "Cyrl"
    assert r["flores"]["maps"]["umap"]["n_neighbors"] == 14 and r["settings"]["umap"]["n_neighbors"] == 15
    w = r["words"]
    wz = d3["words"]
    assert w["langs"] == ["en", "de", "ru"] and w["state"] == "last" and w["n_values"] == len(wz["value_keys"])
    assert wz["value_purity"].shape == (w["n_values"], 8) and wz["pca"].shape == (4, w["n_readings"], 2)
    assert w["values"]["years:1987"]["same_all"] and w["values"]["years:1987"]["one_cluster_from"] is not None
    assert w["values"]["years:1987"]["n_distinct_labels"] == 1 and w["values"]["cities:Paris"]["n_distinct_labels"] == 2
    assert w["n_same_all"] >= 70 and w["cka_values"] >= 3 and wz["cka"].shape == (8, 3, 3)
    assert set(w["pools"]) == {"countries", "cities", "years", "sports", "colors", "animals"}
    assert len(w["silhouette"]["last"]["excl_identical"]["meaning"]) == 8
    assert all(len(v) == 8 for v in w["nearest"]["nearest"].values())
    d = S["m"].config.hidden_size
    for name in ("flores", "flores_2d", "words"):                         # no hidden states were written
        for k, v in d3[name].items():
            assert v.ndim == 0 or v.shape[-1] != d, (name, k, v.shape)


def test_run_D3_time_up(tmp_path):
    if not os.path.isdir(TINY):
        pytest.skip("tiny model missing")
    from xl.modeling import load_model, load_tokenizer
    tok = load_tokenizer(TINY)
    S = {"m": load_model(TINY).eval(), "tok": tok, "pad": tok.pad_token_id, "out": str(tmp_path), "key": "tinyq",
         "left": lambda: 0.5, "flores": {"dev": SENTS}}
    with pytest.raises(TimeUp):
        G.run_D3(S, langs=list(SENTS), n_sent=5, use_umap=False)
    s = json.load(open(os.path.join(tmp_path, "D3", "d3_summary.json"), encoding="utf-8"))
    assert s["flores"] == {"not_run": "time"} and s["words"] == {"not_run": "time"}
