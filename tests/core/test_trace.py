"""Kernel attribution on a synthetic Kineto trace."""

import json
from pathlib import Path

from roofscope.core import (
    trace,
)
from roofscope.core import trace as tr


def _x(name, cat, ts, dur, tid=1, **args):
    return {
        "ph": "X",
        "name": name,
        "cat": cat,
        "ts": ts,
        "dur": dur,
        "tid": tid,
        "pid": 1,
        "args": args,
    }


def test_innermost_range_and_step(tmp_path):
    ev = [
        _x("rs:step#0", "user_annotation", 0, 100),
        _x("rs:layer_other@3#1", "user_annotation", 10, 50),
        _x("rs:qkv_proj@3#2", "user_annotation", 12, 10),
        _x(
            "cudaLaunchKernel", "cuda_runtime", 13, 1, correlation=7
        ),  # inside qkv_proj
        _x(
            "cudaLaunchKernel", "cuda_runtime", 30, 1, correlation=8
        ),  # inside layer_other only
        _x("rs:instr", "user_annotation", 40, 5),
        _x(
            "cuLaunchKernel", "cuda_driver", 41, 1, correlation=9
        ),  # instrumentation
        _x(
            "cudaLaunchKernel", "cuda_runtime", 90, 1, correlation=10
        ),  # step only
        _x(
            "cudaLaunchKernel", "cuda_runtime", 150, 1, correlation=11
        ),  # outside everything
        _x(
            "nvjet_tst_gemm",
            "kernel",
            20,
            5,
            tid=7,
            correlation=7,
            grid=[1, 2, 1],
            block=[128, 1, 1],
        ),
        _x("rms_norm_kernel", "kernel", 31, 2, tid=7, correlation=8),
        _x("topk", "kernel", 42, 1, tid=7, correlation=9),
        _x("copy", "gpu_memcpy", 91, 3, tid=7, correlation=10),
        _x("late", "kernel", 151, 1, tid=7, correlation=11),
    ]
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"traceEvents": ev}))
    ks = {k.name: k for k in tr.parse(p)}
    g = ks["nvjet_tst_gemm"]
    assert (g.label, g.layer, g.inv, g.step, g.is_gemm, g.grid) == (
        "qkv_proj",
        3,
        2,
        0,
        True,
        (1, 2, 1),
    )
    assert (ks["rms_norm_kernel"].label, ks["rms_norm_kernel"].is_gemm) == (
        "layer_other",
        False,
    )
    assert ks["topk"].instr
    assert ks["memcpy:copy"].label == "step"
    assert (ks["late"].label, ks["late"].step) == ("none", -1)
    assert tr.busy_time(list(ks.values())) == 5 + 2 + 1 + 3 + 1


def test_trace_keys_by_pid_tid_and_preserves_equal_span_nesting(tmp_path: Path):
    events = [
        # Outer range then inner range with identical [ts, ts+dur] on (pid=1, tid=10)
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "rs:step#0",
            "pid": 1,
            "tid": 10,
            "ts": 0,
            "dur": 100,
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "rs:mlp@0#0",
            "pid": 1,
            "tid": 10,
            "ts": 0,
            "dur": 100,
        },
        # Same tid=10 on a different pid=2 must NOT swallow pid=1's launch!
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "rs:other@0#0",
            "pid": 2,
            "tid": 10,
            "ts": 0,
            "dur": 100,
        },
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "cudaLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": 10,
            "dur": 5,
            "args": {"correlation": 7},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "gemm_kernel",
            "pid": 0,
            "tid": 7,
            "ts": 20,
            "dur": 30,
            "args": {"correlation": 7},
        },
    ]
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"traceEvents": events}))
    ks = trace.parse(p)
    assert len(ks) == 1
    assert ks[0].step == 0
    assert ks[0].label == "mlp"
