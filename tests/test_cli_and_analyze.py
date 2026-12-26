"""Unit tests for analyze, cli, and Modal backend pure-Python helpers."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import pytest

from roofscope import analyze, cli, models
from roofscope.analyze import write_records
from roofscope.backends import modal_app
from roofscope.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _write_trace(path: Path, events: list[dict]) -> None:
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)


def _sample_events(name: str, rs: str | None) -> list[dict]:
    ev = [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "rs:step#0",
            "pid": 1,
            "tid": 1,
            "ts": 0,
            "dur": 100,
        },
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "cudaLaunchKernel",
            "pid": 1,
            "tid": 1,
            "ts": 10,
            "dur": 5,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": name,
            "pid": 0,
            "tid": 7,
            "ts": 20,
            "dur": 40,
            "args": {
                "correlation": 1,
                "grid": [1, 1, 1],
                "block": [128, 1, 1],
            },
        },
    ]
    if rs is not None:
        ev.insert(
            1,
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": f"rs:{rs}",
                "pid": 1,
                "tid": 1,
                "ts": 5,
                "dur": 50,
            },
        )
    return ev


def test_analyze_strict_eager_matching_and_missing_trace(tmp_path: Path):
    """Analyze must match eager reference on model+mode+engine+quant+kv_dtype and skip missing traces."""
    eager_fp8 = tmp_path / "ar_eager_fp8"
    eager_bf16 = tmp_path / "ar_eager_bf16"
    prod_fp8 = tmp_path / "ar_graph_fp8"
    for d in (eager_fp8, eager_bf16, prod_fp8):
        d.mkdir()

    base_rec = {
        "model": "google/gemma-4-26B-A4B-it",
        "mode": "ar",
        "engine_name": "vllm",
        "quantization": "fp8",
        "kv_cache_dtype": "auto",
        "B": 1,
        "C": 1024,
        "repeat": 0,
        "ctx_window": [1024, 1034],
        "timed": {"steps": 10, "wall_s": 0.1, "step_s": [0.01] * 10},
        "profiled": {"steps": 1, "wall_s": 0.01},
    }

    _write_trace(
        eager_fp8 / "B1_C1024_r0.trace.json.gz",
        _sample_events("k_fp8", "mlp_up@0#0"),
    )
    (eager_fp8 / "B1_C1024_r0.json").write_text(
        json.dumps({**base_rec, "eager": True})
    )

    _write_trace(
        eager_bf16 / "B1_C1024_r0.trace.json.gz",
        _sample_events("k_fp8", "attn@0#0"),
    )
    (eager_bf16 / "B1_C1024_r0.json").write_text(
        json.dumps({**base_rec, "eager": True, "quantization": None})
    )

    _write_trace(
        prod_fp8 / "B1_C1024_r0.trace.json.gz", _sample_events("k_fp8", None)
    )
    (prod_fp8 / "B1_C1024_r0.json").write_text(
        json.dumps({**base_rec, "eager": False})
    )
    # Record with missing companion trace must be skipped cleanly.
    (prod_fp8 / "B2_C1024_r0.json").write_text(
        json.dumps({**base_rec, "eager": False, "B": 2})
    )

    recs = analyze.analyze(tmp_path, models.resolve)
    prod = [r for r in recs if not r.get("eager")]
    assert len(prod) == 1
    assert prod[0]["eager_ref_path"] == str(
        eager_fp8 / "B1_C1024_r0.trace.json.gz"
    )
    assert prod[0]["comp"]["dense"] > 0


def test_cli_predict_and_ceilings_validation(capsys, tmp_path: Path):
    cfg_path = ROOT / "examples" / "book" / "ar_lo.yaml"
    args = argparse.Namespace(
        config=str(cfg_path),
        batch=1,
        context=1024,
        experts=None,
        ceilings=str(ROOT / "examples" / "ceilings" / "h200_burst.json"),
    )
    cli.cmd_predict(args)
    out = json.loads(capsys.readouterr().out)
    assert out["B"] == 1 and out["C"] == 1024
    assert out["roofline_ms"] > 0
    assert "expert" in out["classes"]

    bad_ceil = tmp_path / "bad_ceilings.json"
    bad_ceil.write_text(json.dumps({"result": None}))
    with pytest.raises(ValueError, match="no valid 'result'"):
        cli._ceilings(str(bad_ceil), "h200")


def test_cli_cmd_run_respects_config_backend(monkeypatch):
    calls: list[list[str]] = []

    def fake_call(cmd):
        calls.append(cmd)
        return 0

    monkeypatch.setattr(cli.subprocess, "call", fake_call)
    cfg_path = ROOT / "examples" / "book" / "ar_lo.yaml"
    args = argparse.Namespace(config=str(cfg_path), backend=None)
    with pytest.raises(SystemExit) as exc:
        cli.cmd_run(args)
    assert exc.value.code == 0
    assert (
        calls and calls[0][0] == "modal" and "modal_app.py::run" in calls[0][2]
    )


def test_modal_pack_rejects_paths_outside_the_results():
    with pytest.raises(ValueError, match="invalid result directory name"):
        modal_app.pack.local("../escape")


class _Handle:
    """A spawned Modal call that returns, or raises, `outcome`."""

    def __init__(self, outcome):
        self.outcome, self.cancelled = outcome, False

    def get(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def cancel(self):
        self.cancelled = True


class _Function:
    """A Modal function whose successive calls have the given outcomes."""

    def __init__(self, outcomes):
        self.handles = [_Handle(o) for o in outcomes]
        self.calls: list[dict] = []

    def with_options(self, **_):
        return self

    def spawn(self, run):
        self.calls.append(run)
        return self.handles[len(self.calls) - 1]

    def remote(self, *_):
        return 1000


def _launch(outcomes):
    cfg = load_config(ROOT / "examples" / "book" / "ar_lo.yaml")
    bench = _Function(outcomes)
    runs = cfg.runs()[: len(outcomes)]
    modal_app.launch(cfg, runs, bench, _Function([]), root=cfg.name)
    return bench


def test_modal_launch_gives_every_run_its_own_output_directory():
    bench = _launch([{"error": None}] * 2)
    assert [c["out"] for c in bench.calls] == [
        "/results/book-ar-lo/book-ar-lo_graph"
    ] * 2
    assert [c["repeat"] for c in bench.calls] == [0, 1]


def test_modal_launch_collects_the_other_runs_after_a_failure(capsys):
    with pytest.raises(SystemExit):
        _launch([RuntimeError("container lost"), {"error": None, "out": "ok"}])
    printed = capsys.readouterr().out
    assert "FAILED: container lost" in printed and '"out": "ok"' in printed


def test_modal_launch_cancels_running_containers_when_interrupted():
    cfg = load_config(ROOT / "examples" / "book" / "ar_lo.yaml")
    bench = _Function([KeyboardInterrupt(), {"error": None}])
    with pytest.raises(KeyboardInterrupt):
        modal_app.launch(
            cfg, cfg.runs()[:2], bench, _Function([]), root=cfg.name
        )
    assert all(h.cancelled for h in bench.handles)


def test_records_are_strict_json(tmp_path):
    write_records(
        [{"a": math.nan, "b": [math.inf, 1.0], "c": {"d": -math.inf}}],
        tmp_path / "r.json",
    )
    assert json.loads((tmp_path / "r.json").read_text()) == [
        {"a": None, "b": [None, 1.0], "c": {"d": None}}
    ]
