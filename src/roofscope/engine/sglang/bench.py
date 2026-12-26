"""The bench loop of the SGLang engine: measure decode steps over a grid of (batch, context) points.

Runs inside the GPU container and writes the same files, with the same keys, as the vLLM loop
(`roofscope.engine.vllm.bench`), so that `roofscope.analyze` reads both. One model runner serves
every point of a run (`runner.py`). For each point it prefills B requests of exactly C prompt
tokens of real text (the same workload windows as the vLLM loop) and runs three windows of decode
steps:

1. **warm-up**: `ar_warm_steps` steps;
2. **profiled window P**: `ar_profiled_steps` steps under `torch.profiler`, each wrapped in an
   `rs:step#i` range, also timed by wall clock;
3. **timed window T**: `ar_timed_steps` steps without the profiler, timed by wall clock.

Module times come from P and the step time from T. Per-step times (`step_s`) are measured on the
GPU by CUDA events recorded after every step, so they include the GPU's idle time between steps
but not the host's run-ahead. In production mode the host does not wait for a step before
launching the next one (as SGLang's overlap scheduler, and vLLM's asynchronous scheduling); with
`eager=True`, or `async_scheduling=False`, it synchronises after every step.

**Labels.** With `eager=True` the model runs without CUDA graphs and forward hooks label every
kernel with the module that launched it (`walk.py`; `roofscope.engine.vllm.hooks`). In production
mode (CUDA graphs) module hooks cannot fire, and the analysis carries the eager run's labels over
by kernel name and launch shape (`roofscope.core.labels`). The sampler runs outside the graph and
is labelled `sampler` in both modes. The vocabulary head is not: SGLang computes the logits inside
`model.forward`, hence inside the decode graph, so `lm_head` is labelled in eager runs only and
reaches production runs through the eager reference like every other module.

**Routing.** With `record_routing` and an MoE model, `routing.py` counts the experts each step
selects, per layer, inside the captured graph; the histogram covers windows P and T.

Outputs, per point `B<B>_C<C>_r<repeat>`: a JSON record, the profiler trace of window P
(`.trace.json.gz`), the routing histogram (`.routing.npz`) and the generated tokens
(`.tokens.npz`); per run, the engine description `engine_r<repeat>.json`.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from roofscope.engine.run_config import RunConfig

log = logging.getLogger("roofscope.bench.sglang")

ENGINE_NAME = "sglang"


def validate(cfg: RunConfig) -> None:
    """Refuse the RunConfig settings this engine does not implement."""
    if cfg.mode != "ar":
        raise ValueError(
            f"the SGLang engine measures autoregressive decoding only (mode 'ar'), not {cfg.mode!r}"
        )
    if cfg.fixes:
        raise ValueError(
            f"roofscope.plugins patch vLLM; the SGLang engine cannot apply {cfg.fixes}"
        )
    if cfg.ncu_steps:
        raise ValueError(
            "ncu_steps is implemented for the vLLM engine only, not SGLang"
        )


# ----------------------------------------------------------------------------- the point record


@dataclass(frozen=True)
class Window:
    """A measured window of decode steps: its length, its wall time and its per-step times (s)."""

    steps: int
    wall_s: float
    step_s: list[float] = field(default_factory=list)


def point_record(
    cfg: RunConfig,
    batch: int,
    context: int,
    *,
    sglang_version: str,
    prefill_forwards: int,
    prefill_s: float,
    profiled: Window,
    timed: Window,
    routing_steps: int | None,
    clocks: list[dict[str, Any]],
    engine: Mapping[str, Any],
    trace: str,
    records: Mapping[int, Mapping[str, Any]],
    graph_replays: int,
    point_s: float,
) -> dict[str, Any]:
    """The JSON record of one point, with the keys of the vLLM engine's record.

    Every request decodes from the first step, so `running` is B, `waiting` 0, and a window of n
    steps produces B·n tokens. The context window runs from the prompt plus the tokens produced
    before window P (the prefill's token and the warm-up) to the end of window T.
    """
    import numpy as np

    ctx0 = context + 1 + cfg.ar_warm_steps
    return {
        "model": cfg.model,
        "mode": cfg.mode,
        "eager": cfg.eager,
        "engine_name": ENGINE_NAME,
        ENGINE_NAME: sglang_version,
        "canvas": cfg.canvas,
        "denoise_steps": cfg.denoise_steps,
        "fixes": list(cfg.fixes),
        "B": batch,
        "C": context,
        "repeat": cfg.repeat,
        "ctx_window": [ctx0, ctx0 + profiled.steps + timed.steps],
        "prefill_steps": prefill_forwards,
        "prefill_s": prefill_s,
        "running": batch,
        "waiting": 0,
        "timed": {
            "steps": timed.steps,
            "wall_s": timed.wall_s,
            "tokens": batch * timed.steps,
            "step_s": timed.step_s,
            "median_step_s": float(np.median(timed.step_s)),
        },
        "profiled": {
            "steps": profiled.steps,
            "wall_s": profiled.wall_s,
            "tokens": batch * profiled.steps,
            "step_s": profiled.step_s,
        },
        "routing_steps": routing_steps,
        "clocks": clocks,
        "engine": dict(engine),
        "graph_replays": graph_replays,
        "trace": trace,
        "records": dict(records),
        "point_s": point_s,
    }


def engine_info(
    server_kwargs: Mapping[str, Any], resolved: Any
) -> dict[str, Any]:
    """The engine settings of a run as SGLang resolved them, under the vLLM record's keys.
    `quantization` is the string the analysis compares with "fp8" ("None" without quantization).
    """
    graphs = getattr(resolved, "cuda_graph_config", None)
    decode = getattr(graphs, "decode", None)
    return {
        "engine_args": {
            k: v for k, v in server_kwargs.items() if k != "model_path"
        },
        "cudagraph_mode": str(getattr(decode, "backend", None)),
        "cudagraph_capture_sizes": list(getattr(decode, "bs", None) or []),
        "quantization": str(getattr(resolved, "quantization", None)),
        "kv_cache_dtype": str(getattr(resolved, "kv_cache_dtype", None)),
        "moe_backend": str(getattr(resolved, "moe_runner_backend", None)),
        "attention_backend": str(getattr(resolved, "attention_backend", None)),
    }


# ----------------------------------------------------------------------------- decoding


class Decoding:
    """The decode state of one point: the batch, the last sampled tokens and every token so far."""

    def __init__(self, runner: Any, batch: Any, first_tokens: Any) -> None:
        self.runner, self.batch, self.tokens = runner, batch, first_tokens
        self.history = [
            first_tokens
        ]  # [B] device tensors, one per step, kept on the GPU
        self.steps = 0
        self.graph_replays = 0

    def step(self) -> None:
        """Run one decode step and append the sampled tokens to history."""
        from roofscope.engine.sglang.runner import decode_step

        self.tokens, replayed = decode_step(
            self.runner, self.batch, self.tokens
        )
        self.history.append(self.tokens)
        self.steps += 1
        self.graph_replays += int(replayed)

    def token_arrays(self) -> dict[str, Any]:
        """Every token each request produced, as `req<i>` int32 arrays (the `.tokens.npz` layout)."""
        import numpy as np
        import torch

        produced = torch.stack(self.history, dim=1).cpu().numpy()
        return {
            f"req{i}": np.asarray(row, dtype=np.int32)
            for i, row in enumerate(produced)
        }


def timed_window(
    decoding: Decoding, steps: int, *, labelled: bool, sync_each_step: bool
) -> Window:
    """Run `steps` decode steps; wall time on the host, per-step times from CUDA events.

    With `labelled`, step i runs inside a `rs:step#i` range, which delimits the steps in the trace.
    """
    import torch

    events = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    events[0].record()
    for i in range(steps):
        if labelled:
            with torch.profiler.record_function(f"rs:step#{i}"):
                decoding.step()
        else:
            decoding.step()
        events[i + 1].record()
        if sync_each_step:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    return Window(
        steps,
        wall,
        [events[i].elapsed_time(events[i + 1]) * 1e-3 for i in range(steps)],
    )


# ----------------------------------------------------------------------------- the run


def instrument(model: Any, recorder: Any, num_layers: int) -> dict[str, int]:
    """Register the labelling hooks of `roofscope.engine.vllm.hooks` on every module that
    `walk.module_labels` labels; returns the number of hooked modules per label.
    """
    from roofscope.engine.sglang import walk
    from roofscope.engine.vllm import hooks

    labels = walk.module_labels(walk.module_infos(model), num_layers)
    for name, module in model.named_modules():
        if name in labels:
            label, layer = labels[name]
            params, bytes_per_param = (
                hooks._params(module) if label != "layer_other" else (0, 0.0)
            )
            hooks._attach(
                module, recorder, label, layer, params, bytes_per_param, {}
            )
    return walk.label_counts(labels.values())


@dataclass(frozen=True)
class Session:
    """What every point of a run shares: the model runner, the label and routing recorders
    (the latter None for a dense model or without `record_routing`), the prompt source, and the
    engine description.
    """

    runner: Any
    recorder: Any
    routing: Any
    stream: Any  # the tokenised workload (`prompt_source`)
    frame: Callable[
        [list[int]], list[int]
    ]  # window of C stream tokens -> prompt of C tokens
    engine: Mapping[str, Any]
    sglang_version: str


def run(cfg: RunConfig) -> list[dict[str, Any]]:
    """Measure every point of `cfg` and write its records to `cfg.out`; returns the records."""
    if not cfg.points:
        log.warning("no points to measure for %s", cfg.out)
        return []
    from roofscope.engine.gpu import require
    from roofscope.engine.vllm.bench import (
        _check_routing_capacity,
        environment,
        gpu_info,
    )

    validate(cfg)
    _check_routing_capacity(cfg)
    require(cfg.gpu)
    os.environ.update({k: str(v) for k, v in cfg.env.items()})

    from importlib.metadata import version

    import torch
    from sglang.srt.arg_groups.overrides import resolving_view

    from roofscope.data import prompts
    from roofscope.engine.sglang import routing
    from roofscope.engine.sglang import runner as sgl
    from roofscope.engine.vllm import hooks

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_repo = cfg.tokenizer or cfg.model
    tok_rev = cfg.revision if cfg.tokenizer is None else None
    stream = prompts.token_stream(
        tok_repo, Path(cfg.cache_dir), cfg.prompt_source, revision=tok_rev
    )
    frame = prompts.framer(cfg.prompt_mode, tok_repo, revision=tok_rev)
    recorder = hooks.LabelRecorder(enabled=False)
    setup: dict[str, Any] = {"hooks": {}, "routing": None, "log": []}

    def before_graphs(model_runner: Any) -> None:
        if cfg.eager:
            num_layers = int(
                model_runner.model_config.hf_text_config.num_hidden_layers
            )
            setup["hooks"] = instrument(
                model_runner.model, recorder, num_layers
            )
        if cfg.record_routing:
            setup["routing"], line = routing.install(model_runner.model)
            setup["log"].append(line)

    try:
        t0 = time.time()
        model_runner, server_args = sgl.load(cfg, before_graphs)
        # the sampler runs outside the decode graph, so it is labelled in production runs too
        model_runner.sampler = hooks.Labelled(
            model_runner.sampler, recorder, "sampler"
        )
        einfo = engine_info(
            sgl.server_args_kwargs(cfg), resolving_view(server_args)
        )
        meta = {
            "model": cfg.model,
            "revision": cfg.revision,
            "mode": cfg.mode,
            "eager": cfg.eager,
            "engine_name": ENGINE_NAME,
            ENGINE_NAME: version("sglang"),
            "torch": torch.__version__,
            "gpu": gpu_info(),
            "host": platform.node(),
            "environment": environment(),
            "hooks": sum(setup["hooks"].values()),
            "hooks_by_label": setup["hooks"],
            "runner": type(model_runner).__name__,
            "load_s": time.time() - t0,
            **einfo,
            "patches": setup["log"],
            "config": asdict(cfg),
        }
        (out / f"engine_r{cfg.repeat}.json").write_text(
            json.dumps(meta, indent=1, default=str)
        )
        for line in setup["log"]:
            log.info(line)
        log.info("hooks by label: %s", setup["hooks"])
        session = Session(
            model_runner,
            recorder,
            setup["routing"],
            stream,
            frame,
            einfo,
            version("sglang"),
        )
        return [run_point(cfg, session, b, c) for b, c in cfg.points]
    finally:
        recorder.remove_hooks()


def run_point(
    cfg: RunConfig, session: Session, batch: int, context: int
) -> dict[str, Any]:
    """Prefill, warm up, and measure windows P and T at one (B, C); writes the point's files."""
    import numpy as np
    import torch

    from roofscope.data import prompts
    from roofscope.engine.sglang import routing
    from roofscope.engine.sglang import runner as sgl
    from roofscope.engine.vllm.bench import clocks

    out = Path(cfg.out)
    tag = f"B{batch}_C{context}_r{cfg.repeat}"
    t_point = time.time()
    offset = (
        7919 * batch + context + 1_000_003 * cfg.repeat
    )  # the vLLM loop's offsets: the same text
    windows = [
        session.frame(w)
        for w in prompts.windows(session.stream, batch, context, offset=offset)
    ]
    reqs = sgl.make_requests(windows, tag, sgl.decode_steps(cfg) + 1)
    model_runner, recorder, routing_recorder = (
        session.runner,
        session.recorder,
        session.routing,
    )
    sgl.clear(model_runner)
    # 1. prefill
    if routing_recorder is not None:
        routing_recorder.reset()
    torch.cuda.synchronize()
    t_pre = time.time()
    first_tokens, decode_batch, prefill_forwards = sgl.prefill(
        model_runner, reqs, cfg.max_num_batched_tokens
    )
    torch.cuda.synchronize()
    prefill_s = time.time() - t_pre
    if routing_recorder is not None:
        routing.check_bound(routing_recorder, prefill_forwards)
    decoding = Decoding(model_runner, decode_batch, first_tokens)
    sync_each_step = cfg.eager or not cfg.async_scheduling
    # 2. warm-up
    for _ in range(cfg.ar_warm_steps):
        decoding.step()
    torch.cuda.synchronize()
    if routing_recorder is not None:
        routing_recorder.reset()
    clock_samples = [clocks()]
    # 3. profiled window P
    recorder.drain()
    recorder.enabled = True
    profiler = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    )
    try:
        with profiler:
            profiled = timed_window(
                decoding,
                cfg.ar_profiled_steps,
                labelled=True,
                sync_each_step=sync_each_step,
            )
    finally:
        recorder.enabled = False
        recorder.close_open()
    clock_samples.append(clocks())
    # 4. timed window T
    timed = timed_window(
        decoding,
        cfg.ar_timed_steps,
        labelled=False,
        sync_each_step=sync_each_step,
    )
    clock_samples.append(clocks())
    expected_replays = 0 if cfg.eager else decoding.steps
    if decoding.graph_replays != expected_replays:
        raise RuntimeError(
            f"{tag}: {decoding.graph_replays} of {decoding.steps} decode steps replayed a CUDA graph, "
            f"expected {expected_replays}"
        )
    routing_steps = None
    if routing_recorder is not None:
        hist, routing_steps = routing_recorder.read()
        expected_steps = cfg.ar_profiled_steps + cfg.ar_timed_steps
        if routing_steps != expected_steps:
            raise RuntimeError(
                f"{tag}: {routing_steps} routing rows for {cfg.ar_profiled_steps} + {cfg.ar_timed_steps} steps"
            )
        if hist.numel() > 0 and int(hist.max()) >= 2**16:
            raise RuntimeError(
                f"{tag}: a routing count does not fit the stored uint16"
            )
        np.savez_compressed(
            out / f"{tag}.routing.npz",
            counts=hist.numpy().astype(np.uint16),
            layer_ids=np.asarray(routing_recorder.layer_ids, dtype=np.int32),
            n_prof=cfg.ar_profiled_steps,
            n_timed=cfg.ar_timed_steps,
            n_steps=routing_steps,
        )
    trace_path = out / f"{tag}.trace.json.gz"
    profiler.export_chrome_trace(str(trace_path))
    if cfg.record_tokens:
        np.savez_compressed(
            out / f"{tag}.tokens.npz", **decoding.token_arrays()
        )
    record = point_record(
        cfg,
        batch,
        context,
        sglang_version=session.sglang_version,
        prefill_forwards=prefill_forwards,
        prefill_s=prefill_s,
        profiled=profiled,
        timed=timed,
        routing_steps=routing_steps,
        clocks=clock_samples,
        engine=session.engine,
        trace=trace_path.name,
        records=recorder.drain(),
        graph_replays=decoding.graph_replays,
        point_s=time.time() - t_point,
    )
    (out / f"{tag}.json").write_text(json.dumps(record, default=str))
    log.info(
        "sglang %s %s: %.0f tok/s, %.2f ms/step (profiled %.2f), prefill %.1fs in %d forwards",
        "eager" if cfg.eager else "graph",
        tag,
        batch * timed.steps / timed.wall_s,
        1e3 * timed.wall_s / timed.steps,
        1e3 * profiled.wall_s / profiled.steps,
        prefill_s,
        prefill_forwards,
    )
    return record


def main(argv: list[str] | None = None) -> None:
    """`python -m roofscope.engine.sglang.bench RUN.json`: one run from a JSON RunConfig."""
    import argparse

    logging.basicConfig(level=logging.INFO, format="[roofscope] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="JSON file with RunConfig fields")
    args = parser.parse_args(argv)
    run(RunConfig.from_dict(json.loads(Path(args.config).read_text())))


if __name__ == "__main__":
    main()
