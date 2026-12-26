"""The SGLang bench loop's settings and records, and their analysis, without a GPU.

The last test writes the files of a graph run and of its eager reference as the loop writes them
(records from `point_record`, Chrome traces with one decode step each) and runs
`roofscope.analyze.analyze` on them: the vLLM engine's analysis must read the SGLang engine's output.
"""

import gzip
import json
from pathlib import Path

import pytest

from roofscope.analyze import analyze
from roofscope.core.decoders import DECODERS
from roofscope.core.hf_structure import structure_from_hf_config
from roofscope.engine.run_config import RunConfig
from roofscope.engine.sglang.bench import (
    Window,
    engine_info,
    point_record,
    validate,
)
from roofscope.engine.sglang.runner import (
    decode_steps,
    prefill_groups,
    server_args_kwargs,
)

QWEN3_8B = structure_from_hf_config(
    json.loads(
        (
            Path(__file__).parents[1]
            / "fixtures"
            / "hf_configs"
            / "Qwen_Qwen3-8B.json"
        ).read_text()
    ),
    "Qwen3-8B",
)


def config(**kw) -> RunConfig:
    base = {
        "model": "Qwen/Qwen3-8B",
        "mode": "ar",
        "points": [(1, 1024), (8, 4096)],
        "out": "/tmp/x",
        "ar_warm_steps": 100,
        "ar_profiled_steps": 8,
        "ar_timed_steps": 8,
    }
    return RunConfig(**{**base, **kw})


# ----------------------------------------------------------------------------- settings


def test_graph_runs_capture_exactly_the_batch_sizes_of_the_points():
    kw = server_args_kwargs(
        config(
            quantization="fp8",
            moe_backend="triton",
            extra_engine_args={"mem_fraction_static": 0.8},
        )
    )
    assert (
        kw["cuda_graph_bs_decode"] == [1, 8]
        and kw["cuda_graph_max_bs_decode"] == 8
    )
    assert "disable_cuda_graph" not in kw and kw["disable_prefill_cuda_graph"]
    assert kw["max_running_requests"] == 8
    assert decode_steps(config()) == 100 + 8 + 8  # warm-up, window P, window T
    assert (
        kw["context_length"] == 4096 + 1 + 116 + 64
    )  # longest prompt, prefill token, decode steps, margin
    assert kw["quantization"] == "fp8" and kw["moe_runner_backend"] == "triton"
    assert (
        kw["mem_fraction_static"] == 0.8
    )  # extra engine arguments are SGLang server arguments
    assert "attention_backend" not in kw  # unset fields keep SGLang's defaults


def test_eager_runs_disable_cuda_graphs():
    kw = server_args_kwargs(config(eager=True, repeat=2))
    assert kw["disable_cuda_graph"] and "cuda_graph_bs_decode" not in kw
    assert kw["random_seed"] == 2000


def test_prefill_groups_fit_the_token_budget():
    assert prefill_groups(8, 1024, 16384) == [range(0, 8)]
    assert prefill_groups(8, 4096, 16384) == [range(0, 4), range(4, 8)]
    assert prefill_groups(3, 32768, 16384) == [
        range(0, 1),
        range(1, 2),
        range(2, 3),
    ]  # one request at least


def test_unsupported_settings_are_refused():
    for bad, message in (
        ({"mode": "td"}, "autoregressive"),
        ({"fixes": ["sampler"]}, "plugins"),
        ({"ncu_steps": 1}, "ncu_steps"),
    ):
        with pytest.raises(ValueError, match=message):
            validate(config(**bad))


def test_engine_info_reads_the_resolved_settings():
    class Phase:
        backend, bs = "full", [1, 8]

    class Graphs:
        decode = Phase()

    class Resolved:
        cuda_graph_config, quantization, kv_cache_dtype = (
            Graphs(),
            "fp8",
            "auto",
        )
        moe_runner_backend, attention_backend = "triton", "fa3"

    info = engine_info({"model_path": "m", "random_seed": 0}, Resolved())
    assert (
        info["quantization"] == "fp8"
        and info["cudagraph_mode"] == "full"
        and info["cudagraph_capture_sizes"] == [1, 8]
    )
    assert info["engine_args"] == {"random_seed": 0}
    assert (
        engine_info({}, object())["quantization"] == "None"
    )  # what the analysis reads as "not fp8"


# ----------------------------------------------------------------------------- records


def record(
    cfg: RunConfig, batch: int, context: int, eager: bool, records: dict
) -> dict:
    return point_record(
        cfg,
        batch,
        context,
        sglang_version="0.5.23",
        prefill_forwards=1,
        prefill_s=0.5,
        profiled=Window(1, 1.3e-3, [1.3e-3]),
        timed=Window(1, 1e-3, [1e-3]),
        routing_steps=None,
        clocks=[],
        engine={"quantization": "None"},
        trace=f"B{batch}_C{context}_r0.trace.json.gz",
        records=records,
        graph_replays=0 if eager else 1 + cfg.ar_warm_steps,
        point_s=10.0,
    )


def test_point_record_has_the_vllm_record_keys():
    cfg = config(ar_profiled_steps=1, ar_timed_steps=1)
    rec = record(cfg, 8, 1024, False, {})
    vllm_keys = {
        "model",
        "mode",
        "eager",
        "canvas",
        "denoise_steps",
        "fixes",
        "B",
        "C",
        "repeat",
        "ctx_window",
        "prefill_steps",
        "prefill_s",
        "running",
        "waiting",
        "timed",
        "profiled",
        "routing_steps",
        "clocks",
        "engine",
        "trace",
        "records",
        "point_s",
    }
    assert (
        vllm_keys <= rec.keys()
        and rec["engine_name"] == "sglang"
        and rec["sglang"] == "0.5.23"
    )
    assert rec["ctx_window"] == [
        1024 + 1 + 100,
        1024 + 1 + 100 + 2,
    ]  # prompt, prefill token, warm-up; then P and T
    assert rec["timed"]["tokens"] == 8 and rec["timed"]["median_step_s"] == 1e-3
    assert rec["running"] == 8 and rec["waiting"] == 0


def chrome_trace(
    path: Path,
    kernels: list[tuple[str, int, int]],
    ranges: list[tuple[str, int, int]],
    launches: list[tuple[int, int]],
) -> None:
    """A Kineto trace: `ranges` (name, start, end) on the host thread, `launches` (time,
    correlation) on it, and `kernels` (name, start, correlation) of 100 us each on the GPU.
    """
    events = [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": name,
            "ts": start,
            "dur": end - start,
            "tid": 1,
        }
        for name, start, end in ranges
    ]
    events += [
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "launch",
            "ts": ts,
            "dur": 1,
            "tid": 1,
            "args": {"correlation": corr},
        }
        for ts, corr in launches
    ]
    events += [
        {
            "ph": "X",
            "cat": "kernel",
            "name": name,
            "ts": ts,
            "dur": 100,
            "tid": 7,
            "args": {
                "correlation": corr,
                "grid": [1, 1, 1],
                "block": [128, 1, 1],
            },
        }
        for name, ts, corr in kernels
    ]
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)


def test_analyze_reads_a_graph_run_labelled_by_its_eager_reference(
    tmp_path: Path,
):
    eager_dir, graph_dir = tmp_path / "point_eager", tmp_path / "point_graph"
    for d, eager in ((eager_dir, True), (graph_dir, False)):
        d.mkdir()
        labels = (
            {
                1: {"label": "qkv_proj", "layer": 0},
                2: {"label": "sampler", "layer": -1},
            }
            if eager
            else {}
        )
        rec = record(
            config(
                points=[(1, 1024)],
                ar_profiled_steps=1,
                ar_timed_steps=1,
                eager=eager,
            ),
            1,
            1024,
            eager,
            labels,
        )
        (d / "B1_C1024_r0.json").write_text(json.dumps(rec))
    # eager: every module call opens its own range, so each kernel has its own launch
    chrome_trace(
        eager_dir / "B1_C1024_r0.trace.json.gz",
        kernels=[
            ("nvjet_gemm", 100, 1),
            ("attn_decode", 200, 2),
            ("sampling_kernel", 300, 3),
        ],
        ranges=[
            ("rs:step#0", 0, 1000),
            ("rs:qkv_proj@0#1", 10, 20),
            ("rs:attn@0#2", 30, 40),
            ("rs:sampler@-1#3", 50, 60),
        ],
        launches=[(15, 1), (35, 2), (55, 3)],
    )
    # graph: one graph launch for the forward, which the parser cannot label; the sampler is outside the graph
    chrome_trace(
        graph_dir / "B1_C1024_r0.trace.json.gz",
        kernels=[
            ("nvjet_gemm", 100, 9),
            ("attn_decode", 200, 9),
            ("sampling_kernel", 300, 10),
        ],
        ranges=[("rs:step#0", 0, 1000), ("rs:sampler@-1#1", 50, 60)],
        launches=[(15, 9), (55, 10)],
    )
    records = {
        r["config"]: r
        for r in analyze(
            tmp_path, lambda model, mode: (QWEN3_8B, DECODERS[mode])
        )
    }
    graph = records["point_graph"]
    assert graph["eager_ref"] == "point_eager/B1_C1024_r0"
    assert graph["comp"]["dense"] == pytest.approx(100e-6)
    assert graph["comp"]["attn_global"] == pytest.approx(100e-6)
    assert graph["comp"]["sampler"] == pytest.approx(100e-6)
    assert graph["unmatched_frac"] == 0.0
    assert sum(graph["comp"].values()) == pytest.approx(graph["t"]) and graph[
        "t"
    ] == pytest.approx(1e-3)
    assert records["point_eager"]["eager"] and records["point_eager"][
        "t"
    ] == pytest.approx(1e-3)
