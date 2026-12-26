"""Evaluation configs: validation, and expansion into engine runs."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from roofscope.config import EvalConfig, load_config
from roofscope.engine.run_config import RunConfig
from roofscope.plugins import validate as validate_plugins

BOOK = Path(__file__).parents[1] / "examples" / "book"


@pytest.mark.parametrize("name", ["ar", "td", "tdstock"])
def test_book_examples_cover_the_grid_of_the_book(name):
    points, measured_context = [], set()
    for part in ("lo", "hi"):
        cfg = load_config(BOOK / f"{name}_{part}.yaml")
        runs = cfg.runs()
        graph = [r for r in runs if not r["eager"]]
        assert [r["repeat"] for r in graph] == list(range(6))
        assert len(runs) == 7  # and one eager reference
        run = RunConfig.from_dict({**graph[0], "out": "/tmp/x"})
        points += run.points
        # both decoders are measured at the same mean generated length
        if run.mode == "ar":
            before = run.ar_warm_steps + run.ar_profiled_steps
        else:
            before = run.canvas * (
                1 + run.warm_canvases + run.profiled_canvases
            )
        measured_context.add(before)
    assert len(points) == len(set(points)) == 27
    assert measured_context == {1024}


def test_unknown_fields_are_errors():
    with pytest.raises(ValidationError):
        EvalConfig.model_validate(
            {
                "name": "x",
                "model": {"id": "m"},
                "decoder": {"mode": "ar"},
                "grid": {"batch": [1], "context": [1024]},
                "windos": {},
            }
        )


def test_empty_grid_is_an_error():
    with pytest.raises(ValidationError):
        EvalConfig.model_validate(
            {
                "name": "x",
                "model": {"id": "m"},
                "decoder": {"mode": "ar"},
                "grid": {},
            }
        )


def test_points_are_context_major_and_exclusions_apply():
    cfg = EvalConfig.model_validate(
        {
            "name": "x",
            "model": {"id": "m"},
            "decoder": {"mode": "ar"},
            "grid": {
                "batch": [1, 2],
                "context": [10, 20],
                "exclude": [[2, 20]],
            },
        }
    )
    assert cfg.grid.expanded() == [(1, 10), (2, 10), (1, 20)]


def config(**fields) -> EvalConfig:
    base = {
        "name": "x",
        "model": {"id": "m"},
        "decoder": {"mode": "ar"},
        "grid": {"batch": [1], "context": [1024]},
    }
    return EvalConfig.model_validate({**base, **fields})


def test_plugins_and_config_validation():
    validate_plugins(["window", "moe_ws"])
    with pytest.raises(ValueError, match="unknown plugin"):
        validate_plugins(["nonexistent"])

    base = {
        "name": "t",
        "model": {"id": "google/gemma-4-26B-A4B-it"},
        "decoder": {"mode": "ar"},
        "hardware": {"gpu": "a100"},
        "precision": {"weights": "fp8"},
        "grid": {"batch": [1], "context": [1024]},
    }
    with pytest.raises(ValueError, match="FP8"):
        EvalConfig.model_validate(base)

    with pytest.raises(ValueError, match=r"Hopper|H100|SM90|attn512"):
        EvalConfig.model_validate(
            {
                **base,
                "precision": {"weights": "checkpoint"},
                "decoder": {"mode": "td"},
                "engine": {"plugins": ["attn512"]},
            }
        )

    sgl = EvalConfig.model_validate(
        {
            **base,
            "hardware": {"gpu": "h200"},
            "precision": {"weights": "checkpoint"},
            "engine": {"name": "sglang", "version": "0.5.23"},
        }
    )
    assert sgl.engine.name == "sglang" and sgl.engine.version == "0.5.23"


def test_config_rejects_contradictions():
    with pytest.raises(ValidationError):
        config(grid={"batch": [1], "context": [1024], "repeats": 0})
    with pytest.raises(ValidationError):
        config(grid={"points": [[1, 1024]], "exclude": [[1, 1024]]})
    with pytest.raises(ValidationError):
        config(decoder={"mode": "td"}, engine={"name": "sglang"})


def test_td_on_b200_is_refused():
    with pytest.raises(ValidationError, match="FlashAttention 4"):
        config(decoder={"mode": "td"}, hardware={"gpu": "b200"})
