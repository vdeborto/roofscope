"""From an evaluation config to the inputs of the cost model."""

import json
from pathlib import Path

import pytest

from roofscope import evaluation
from roofscope.config import EvalConfig
from roofscope.core import costmodel as cm
from roofscope.core import structure as st
from roofscope.core.hf_structure import (
    structure_from_hf_config,
)

HF = Path(__file__).parents[0] / "fixtures" / "hf_configs"


def load(name: str) -> st.Structure:
    return structure_from_hf_config(
        json.loads((HF / f"{name}.json").read_text()), name
    )


def config(**fields) -> EvalConfig:
    base = {
        "name": "x",
        "model": {"id": "m"},
        "decoder": {"mode": "ar"},
        "grid": {"batch": [1], "context": [1024]},
    }
    return EvalConfig.model_validate({**base, **fields})


def test_an_fp8_checkpoint_is_accounted_with_fp8_gemms():
    cfg = config(precision={"weights": "checkpoint"})
    assert evaluation.formats(cfg, load("Qwen_Qwen3.5-35B-A3B-FP8")).fp8_weights
    assert not evaluation.formats(cfg, load("Qwen_Qwen3.5-35B-A3B")).fp8_weights
    assert evaluation.formats(
        config(precision={"weights": "fp8"}), load("Qwen_Qwen3-8B")
    ).fp8_weights


def test_td_work_comes_from_the_config_and_early_exit_is_refused():
    cfg = config(decoder={"mode": "td", "canvas": 64, "denoise_steps": 6})
    assert evaluation.work(cfg) == cm.Work(b=64, S=6)
    with pytest.raises(NotImplementedError):
        evaluation.work(config(decoder={"mode": "td", "early_exit": True}))
