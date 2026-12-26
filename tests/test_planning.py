"""Which points of a grid fit in GPU memory."""

import json
from pathlib import Path

import pytest

from roofscope import models, planning
from roofscope.config import EvalConfig
from roofscope.core import (
    hardware,
)
from roofscope.core.hf_structure import (
    structure_from_hf_config,
)
from roofscope.core.structure import Structure
from roofscope.planning import infeasible_points

HF = Path(__file__).parents[0] / "fixtures" / "hf_configs"


def load(name: str) -> Structure:
    return structure_from_hf_config(
        json.loads((HF / f"{name}.json").read_text()), name
    )


def test_planning_sglang_mem_fraction_and_ar_prefill():
    cfg = EvalConfig.model_validate(
        {
            "name": "sgl",
            "model": {"id": "Qwen/Qwen3-8B"},
            "decoder": {"mode": "ar"},
            "hardware": {"gpu": "h200"},
            "engine": {"name": "sglang", "args": {"mem_fraction_static": 0.5}},
            "grid": {"batch": [1, 1024], "context": [1024, 16384]},
        }
    )
    model, _ = models.resolve("Qwen/Qwen3-8B", "ar")
    p_small = planning.point_plan(cfg, model, 1, 1024)
    assert p_small.available_bytes == pytest.approx(
        0.5 * hardware.DATASHEETS["h200"].memory_bytes
    )
    assert p_small.fits is True
    bad = planning.infeasible_points(cfg, model)
    assert (1024, 16384) in bad
    assert (1, 1024) not in bad


def test_only_the_largest_qwen3_8b_point_does_not_fit():
    cfg = EvalConfig.model_validate(
        {
            "name": "qwen3-8b",
            "model": {"id": "Qwen/Qwen3-8B"},
            "decoder": {"mode": "ar"},
            "grid": {"batch": [1, 8, 64], "context": [1024, 16384]},
            "windows": {"warm": 976, "profiled": 48, "timed": 48},
            "precision": {"weights": "fp8"},
        }
    )
    # B = 64 at C = 16k needs about 157 GB of KV cache in BF16: only (64, 16384) does not fit
    assert infeasible_points(cfg, load("Qwen_Qwen3-8B")) == [(64, 16384)]
