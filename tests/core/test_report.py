"""The report: which points it accounts, which it lists as skipped, and how it renders."""

import json
from pathlib import Path

import pytest

from roofscope.core import costmodel as cm
from roofscope.core import (
    decoders,
    hardware,
    report,
)
from roofscope.core import structure as st
from roofscope.core.decoders import DECODERS
from roofscope.core.hardware import DATASHEETS, Ceilings
from roofscope.core.hf_structure import (
    structure_from_hf_config,
)

HF = Path(__file__).parents[1] / "fixtures" / "hf_configs"


def load(name: str) -> st.Structure:
    return structure_from_hf_config(
        json.loads((HF / f"{name}.json").read_text()), name
    )


def _record(**kw):
    base = {
        "config": "x_graph",
        "B": 1,
        "C": 1024,
        "t": 4e-3,
        "U_meas": None,
        "U_P": None,
        "U_theory": 0.0,
        "C_mid": 2000.0,
        "unmatched_frac": 0.0,
        "instr": 0.0,
        "profiler_overhead": 0.05,
        "tokens_per_step": 1,
        "routing": {},
        "comp": {
            "dense": 2e-3,
            "attn_global": 0.5e-3,
            "head": 0.5e-3,
            "outside": 0.5e-3,
            "idle": 0.5e-3,
        },
    }
    return {**base, **kw}


def test_report_excludes_aggregated_points_from_skipped_and_gains():
    rec_ok = {
        "config": "ar",
        "B": 1,
        "C": 1024,
        "C_mid": 1029.0,
        "eager": False,
        "partial": False,
        "mode": "ar",
        "quantization": "fp8",
        "kv_cache_dtype": "auto",
        "t": 0.010,
        "t_P_eff": 0.010,
        "instr": 0.0,
        "profiler_overhead": 0.0,
        "unmatched_frac": 0.0,
        "tokens_per_step": 1.0,
        "comp": {
            "experts": 0.003,
            "router": 0.0,
            "dense": 0.002,
            "attn_window": 0.001,
            "attn_global": 0.001,
            "head": 0.001,
            "outside": 0.001,
            "idle": 0.001,
        },
        "idle_neg": 0.0,
        "U_meas": 8.0,
        "U_P": 8.0,
        "U_theory": 8.0,
    }
    rec_partial = {**rec_ok, "partial": True}
    ceil = hardware.Ceilings.from_datasheet(hardware.DATASHEETS["h200"])
    rep_ar = report.build(
        [rec_ok, rec_partial],
        run_name="ar",
        model=cm.gemma4_26b(),
        decoder=decoders.Autoregressive(),
        ceilings=ceil,
        fp8_weights=True,
    )
    assert len(rep_ar["points"]) == 1
    assert rep_ar["skipped"] == []

    rec_td = {**rec_ok, "config": "td", "mode": "td", "t": 0.050}
    rep_td = report.build(
        [rec_td],
        run_name="td",
        model=cm.gemma4_26b(),
        decoder=decoders.BlockDiffusion(),
        ceilings=ceil,
        fp8_weights=True,
    )
    rows = report.gains(rep_td, rep_ar)
    assert len(rows) == 1
    assert rows[0]["measured"] > 0 and rows[0]["bound"] > 0


def test_report_of_a_dense_model_renders_without_meta():
    s = load("Qwen_Qwen3-8B")
    rep = report.build(
        [_record()],
        run_name="x_graph",
        model=s,
        decoder=DECODERS["ar"],
        ceilings=Ceilings.from_datasheet(DATASHEETS["h200"]),
        fp8_weights=False,
    )
    assert len(rep["points"]) == 1 and rep["skipped"] == []
    md = report.to_markdown(rep)
    assert "| experts |" not in md and "U uniform" not in md


def test_report_lists_moe_points_without_routing_instead_of_dropping_them():
    s = load("Qwen_Qwen3-30B-A3B")
    rep = report.build(
        [_record()],
        run_name="x_graph",
        model=s,
        decoder=DECODERS["ar"],
        ceilings=Ceilings.from_datasheet(DATASHEETS["h200"]),
        fp8_weights=True,
    )
    assert rep["points"] == [] and rep["skipped"][0]["reason"].startswith(
        "MoE model without"
    )
    assert "Not accounted: B = 1" in report.to_markdown(rep)


def test_repeats_disagree_only_when_the_median_can_follow_a_slow_repeat():
    two = {"repeats": 2, "t": 6.0, "t_min": 4.0, "t_max": 8.0}
    three_one_slow = {"repeats": 3, "t": 4.1, "t_min": 4.0, "t_max": 8.0}
    three_two_slow = {"repeats": 3, "t": 7.0, "t_min": 4.0, "t_max": 8.0}
    assert report.repeats_disagree(two) and report.repeats_disagree(
        three_two_slow
    )
    assert not report.repeats_disagree(three_one_slow)


def test_report_refuses_repeats_from_different_gpus():
    s = load("Qwen_Qwen3-8B")
    records = [
        _record(repeat=0, gpu="NVIDIA H100 80GB HBM3"),
        _record(repeat=1, gpu="NVIDIA H200"),
    ]
    with pytest.raises(ValueError, match="different GPUs"):
        report.build(
            records,
            run_name="x_graph",
            model=s,
            decoder=DECODERS["ar"],
            ceilings=Ceilings.from_datasheet(DATASHEETS["h100"]),
            fp8_weights=True,
        )


def test_partial_points_are_listed_with_the_kv_capacity():
    s = load("Qwen_Qwen3-8B")
    records = [
        _record(),
        _record(B=64, partial=True, running=23, kv_cache_tokens=45212),
    ]
    rep = report.build(
        records,
        run_name="x_graph",
        model=s,
        decoder=DECODERS["ar"],
        ceilings=Ceilings.from_datasheet(DATASHEETS["h200"]),
        fp8_weights=True,
    )
    (skip,) = rep["skipped"]
    assert (
        skip["B"] == 64
        and "23 of 64" in skip["reason"]
        and "45,212 tokens" in skip["reason"]
    )
