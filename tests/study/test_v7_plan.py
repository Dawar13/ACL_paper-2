"""v7 (FINAL) plan: the fixed job order, the Tier 2 cut rank, and the adapter-import registration."""
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))


def _rn():
    return types.SimpleNamespace(out={"steps": {}}, a=types.SimpleNamespace(max_minutes=165), mark=lambda *a: None)


def test_v7_order_is_decisive_first_and_tier2_is_cut_rank_1():
    import study_jobs as J
    steps = J.plan("v7", _rn(), tiny=True)
    names = [s.name for s in steps]
    core = [n for n in names if ":E1:" in n or ":B" in n or n.endswith(":E2")]
    first = lambda pre: next(i for i, n in enumerate(names) if n.startswith(pre))
    # Llama E1 -> B1 -> B5, then Qwen E1 -> B1 -> B5, then Llama E2 -> B2 -> B4, then Tier 2
    assert first("l8:E1") < first("l8:B1") < first("l8:B5") < first("q7:E1") < first("q7:B1") < first("q7:B5") \
        < first("l8:E2") < first("l8:B2") < first("l8:B4") < first("mistral:T1") < first("q7:B4") < first("q7:B2")
    assert [a for a in ("T1", "T7", "parent-native") if f"l8:E1:{a}" in names] == ["T1", "T7", "parent-native"]
    tier2 = [s for s in steps if s.name.startswith("mistral:") or s.name.startswith(("q7:B4", "q7:B2"))]
    assert tier2 and all(s.cut == 1 for s in tier2)
    assert all(s.cut is None for s in steps if s not in tier2)
    for k in ("l8", "q7"):                                          # both worlds of every Tier 1 B arm, then M1 on A
        for a in ("B1", "B5"):
            assert f"{k}:{a}:P1A" in names and f"{k}:{a}:P1B" in names and f"{k}:M1:{a}" in names
    assert "q7:G-in" not in names and "l8:G-in" in names
    assert core


def test_v7_adapters_registers_uploaded_states(tmp_path, monkeypatch):
    import study_jobs as J
    for arm in ("T1", "T7"):
        d = tmp_path / f"l8_{arm}_P1A"
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps({"r": 16}))
    (tmp_path / ".done_l8").write_text("")
    monkeypatch.setattr(J, "V7_UPLOAD", str(tmp_path))
    Rn = _rn()
    res = J.s_v7_adapters("l8")(Rn, {"left": lambda: 100.0})
    assert res["T1"]["status"] == "ok" and res["T7"]["status"] == "ok"
    assert J._path(Rn, "l8", "T7", "P1A") == os.path.abspath(str(tmp_path / "l8_T7_P1A"))
    assert "adapter_config.json" in res["T1"]["sha256"]


def test_v7_adapters_reports_a_missing_upload(tmp_path, monkeypatch):
    import study_jobs as J
    (tmp_path / ".done_q7").write_text("")
    monkeypatch.setattr(J, "V7_UPLOAD", str(tmp_path))
    Rn = _rn()
    res = J.s_v7_adapters("q7")(Rn, {"left": lambda: 100.0})
    assert res["T1"]["status"].startswith("missing upload")
    assert J._get(Rn, "q7", "T1", "P1A") == {}
