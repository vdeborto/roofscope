"""The Python cost model must reproduce the book's JavaScript calculator to 1e-9 relative.

`fixtures/js_reference.json` is written by `fixtures/dump_js.js` from `fixtures/bdmodel.js`, the
calculator's source as the book ships it.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from roofscope.core import costmodel as cm
from roofscope.core.model_config import model_from_hf_config

FIXTURES = Path(__file__).parents[1] / "fixtures"
REF = json.loads((FIXTURES / "js_reference.json").read_text())
CONFIGS = FIXTURES / "hf_configs"


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


@pytest.mark.parametrize(
    "row",
    REF,
    ids=lambda r: f"sparse={r['sparse']}-fp8={r['fp8']}-B{r['B']}-C{r['C']}",
)
def test_matches_js(row):
    hw = replace(cm.HARDWARE["h200"], fp8=row["fp8"])
    o = cm.Opts(bw=1 if row["fp8"] else 2)
    w = cm.Work(B=row["B"])
    m = cm.sparsify(cm.gemma4_26b()) if row["sparse"] else cm.gemma4_26b()
    s = cm.steady(m, w, o, hw, row["C"])
    assert close(s["gain"], row["gain"])
    assert close(s["ar"].t, row["arT"])
    assert close(s["ar"].tSum, row["arTSum"])
    assert close(s["d1"].t, row["d1T"])
    assert close(s["cm"].t, row["cmT"])
    ar = cm.pass_cost(m, cm.ar_decode(w, row["C"]), o)
    d1 = cm.pass_cost(m, cm.td_denoise(w, row["C"], 1), o)
    assert close(ar.F, row["arF"]) and close(ar.Q, row["arQ"])
    assert close(d1.F, row["d1F"]) and close(d1.Q, row["d1Q"])
    for c in cm.CLASSES:
        for k in ("F", "Q"):
            assert close(ar.cls[c][k], row["arCls"][c][k]), (c, k)
            assert close(d1.cls[c][k], row["d1Cls"][c][k]), (c, k)


def test_hf_config_matches_hand_built():
    cfg = json.loads((CONFIGS / "diffusiongemma_config.json").read_text())
    m = model_from_hf_config(cfg)
    ref = cm.gemma4_26b()
    for f in (
        "d",
        "V",
        "window",
        "fD",
        "E",
        "k",
        "fE",
        "fSC",
        "self_cond",
        "tied",
        "layers",
    ):
        assert getattr(m, f) == getattr(ref, f), f
    ar = model_from_hf_config(
        json.loads((CONFIGS / "gemma4_config.json").read_text())
    )
    assert not ar.self_cond and ar.layers == ref.layers and ar.E == 128


def test_predict_step_td_averages_canvas():
    m, hw = cm.gemma4_26b(), cm.HARDWARE["h200"]
    p = cm.predict_step(m, "td", 1, 1024, hw)
    s = cm.steady(m, cm.Work(B=1), cm.Opts(), hw, 1024)
    assert close(p["t_whole"] * 15, s["canvas"])
    assert close(p["tokens_per_step"], 256 / 15)


def test_costmodel_predict_step_fp8_bound_and_zero_component():
    """predict_step must use peakFp8 for FP8 bound classification and 'none' for zero work."""
    m = cm.gemma4_26b()
    hw = cm.HW("test", peak=100e12, peak_fp8=400e12, bw=1e12, fp8=True)
    # Dense class at B=150 has AI ~ 150, between BF16 ridge (100) and FP8 ridge (400).
    t = cm.predict_step(m, "ar", 150, 1024, hw)
    assert t["cls"]["dense"]["bound"] == "memory"

    dense = replace(cm.gemma4_26b(), E=0, k=0, fE=0)
    t_dense = cm.predict_step(dense, "ar", 1, 1024, hw)
    assert (
        t_dense["cls"]["expert"]["F"] == 0.0
        and t_dense["cls"]["expert"]["Q"] == 0.0
    )
    assert t_dense["cls"]["expert"]["bound"] == "none"

    with pytest.raises(ValueError, match=">= 1"):
        cm.predict_step(m, "td", 1, 1024, hw, w=cm.Work(S=0))
