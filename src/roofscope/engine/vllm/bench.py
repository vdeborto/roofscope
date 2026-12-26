"""The bench loop: measure engine steps of a vLLM model over a grid of (batch, context) points.

Runs inside the GPU container. One engine serves every point of a run. For each point it submits
B requests with exactly C prompt tokens of real text, steps the engine until every request is
decoding, then runs three windows:

1. **warm-up**: `warm_canvases` canvases (TD) or `ar_warm_steps` steps (AR). AR warms up long enough
   that both decoders are measured at the same mean context;
2. **profiled window P**: the steps run under `torch.profiler`, each wrapped in an `rs:step#i` range,
   and are also timed by wall clock;
3. **timed window T**: as many steps again, without the profiler, timed by wall clock.

Module times come from P, the step time from T, and the ratio of the two wall times measures the
profiler's overhead. With `record_routing`, the routing counter histograms the router's
choices per step, layer and expert inside the forward pass (`routing_counter.py`), so expert counts
come from the measured run itself.

With `ncu_steps`, the point ends with that many steps bracketed for Nsight Compute, which then
counts every kernel's DRAM bytes (`roofscope.measure.ncu`, run with `ncu --profile-from-start off`).

With `eager=True` the model runs without torch.compile and CUDA graphs, and every kernel is labelled
with the module that launched it (`hooks.py`). A TD step is one forward pass; windows are whole
canvases of S + 1 passes.

Outputs, per point `B<B>_C<C>_r<repeat>`: a JSON record, the profiler trace of window P, the
routing histogram (`.routing.npz`) and the generated tokens (`.tokens.npz`); per run, the engine
description `engine_r<repeat>.json`.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from roofscope.engine.run_config import RunConfig

log = logging.getLogger("roofscope.bench")

#: Models measured in the book: their eager runs label kernels with the module-name rules `hooks.LABEL_RULES`.
BOOK_MODELS = ("google/gemma-4-26B-A4B-it", "google/diffusiongemma-26B-A4B-it")


# ----------------------------------------------------------------------------- engine


def _engine_parts(llm: Any) -> tuple[Any, Any]:
    """(engine_core, model_runner) of an in-process V1 engine."""
    eng = llm.llm_engine
    core = getattr(eng, "engine_core", None)
    core = getattr(core, "engine_core", core)
    executor = getattr(core, "model_executor", None)
    worker = getattr(executor, "driver_worker", None)
    worker = getattr(worker, "worker", worker)
    return core, getattr(worker, "model_runner", None)


def _nvidia_smi(query: str, units: bool = True) -> dict[str, Any]:
    from roofscope.engine.gpu import _first_visible_gpu

    fmt = "csv,noheader" if units else "csv,noheader,nounits"
    cmd = ["nvidia-smi", f"--query-gpu={query}", f"--format={fmt}"]
    gpu_id = _first_visible_gpu()
    if gpu_id is not None:
        cmd.extend(["-i", gpu_id])
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=True
        )
        lines = [line.strip() for line in r.stdout.splitlines() if line.strip()]
        if not lines:
            return {"error": "empty nvidia-smi output"}
        return dict(
            zip(
                query.split(","),
                [s.strip() for s in lines[0].split(",")],
                strict=False,
            )
        )
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e)}


def _check_gpu(cfg: RunConfig) -> None:
    """Stop before any measurement when the GPU is not the one the config asks for."""
    from roofscope.engine.gpu import require

    require(cfg.gpu)


def gpu_info() -> dict[str, Any]:
    """Query static and current GPU metadata from nvidia-smi."""
    return _nvidia_smi(
        "name,memory.total,driver_version,clocks.max.sm,clocks.sm,power.limit,temperature.gpu"
    )


def environment() -> dict[str, Any]:
    """What else can change a step's host time: the host CPU and the versions of the packages on
    the step's path (idle time per step differed by about 0.27 ms between two containers with
    different GPU drivers and package sets).
    """
    from importlib import metadata

    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        lines = []
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in lines
            if line.startswith("model name")
        ),
        "unknown",
    )
    versions = {}
    for package in (
        "torch",
        "triton",
        "vllm",
        "transformers",
        "flashinfer-python",
        "numpy",
        "ray",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "packages": versions,
    }


def clocks() -> dict[str, Any]:
    """Query current SM/memory clocks, temperature, and power draw."""
    return _nvidia_smi(
        "clocks.sm,clocks.mem,temperature.gpu,power.draw", units=False
    )


def generation_tokens(cfg: RunConfig) -> int:
    """Generation headroom per request. The B prompts of a point prefill over many steps while the
    first requests already decode, so a request must be able to generate through the whole prefill
    of the others plus the measurement windows; requests are aborted afterwards, and the paged KV
    cache only holds what was actually generated.
    """
    if cfg.mode == "td":
        canvases = (
            cfg.warm_canvases + cfg.profiled_canvases + cfg.timed_canvases + 4
        )
        return canvases * cfg.canvas + cfg.prefill_headroom
    return (
        cfg.ar_warm_steps
        + cfg.ar_profiled_steps
        + cfg.ar_timed_steps
        + 32
        + cfg.prefill_headroom
    )


def td_generation_config_dir(
    model: str,
    denoise_steps: int,
    workdir: Path | None = None,
    revision: str | None = None,
) -> str:
    """A directory holding DiffusionGemma's config and a generation config with a fixed number of
    denoising passes and early exit off, so that every canvas takes exactly S + 1 steps.
    """
    import shutil
    import tempfile
    from importlib.resources import files

    from huggingface_hub import hf_hub_download

    if workdir is None:
        workdir = Path(tempfile.mkdtemp(prefix="roofscope_gen_config_"))
    else:
        workdir.mkdir(parents=True, exist_ok=True)
    template = files("roofscope").joinpath(
        "resources/configs/dgemma_fixed_s14/generation_config.json"
    )
    gen = json.loads(template.read_text())
    gen["max_denoising_steps"] = denoise_steps
    (workdir / "generation_config.json").write_text(json.dumps(gen))
    model_path = Path(model)
    cfg_src = (
        model_path / "config.json"
        if model_path.is_dir() and (model_path / "config.json").exists()
        else Path(hf_hub_download(model, "config.json", revision=revision))
    )
    shutil.copy(cfg_src, workdir / "config.json")
    return str(workdir)


class MoEConfigLog(logging.Handler):
    """Collects vLLM's messages about the tile configuration of its fused-MoE Triton kernel: the
    tuned file it read, or "Using default MoE config" when it found none for this GPU and shape.
    """

    LOGGER = "vllm.model_executor.layers.fused_moe.fused_moe"

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Record unique fused-MoE tile configuration log lines."""
        msg = record.getMessage()
        if "MoE config" in msg or "configuration from" in msg:
            short = msg.split(" for MoE layer")[0].split(". Performance")[0]
            if short not in self.messages:
                self.messages.append(short)


class KVCacheLog(logging.Handler):
    """Collects the KV-cache capacity vLLM allocates ("GPU KV cache size: N tokens"), which for
    hybrid models (window and global layers) can be well below what the cache itself needs.
    """

    LOGGER = "vllm.v1.core.kv_cache_utils"

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.tokens: int | None = None

    def emit(self, record: logging.LogRecord) -> None:
        """Parse and store the reported GPU KV-cache token capacity."""
        msg = record.getMessage()
        if "GPU KV cache size:" in msg:
            self.tokens = int(
                msg.split("GPU KV cache size:")[1]
                .split("tokens")[0]
                .replace(",", "")
                .strip()
            )


def build_engine(cfg: RunConfig) -> tuple[Any, dict[str, Any]]:
    """An in-process vLLM engine sized for the run's largest point."""
    from vllm import LLM  # type: ignore[attr-defined]

    b_max = max(b for b, _ in cfg.points)
    c_max = max(c for _, c in cfg.points)
    max_len = c_max + generation_tokens(cfg) + 2 * cfg.canvas
    # The warm-up dummy batch must not be longer than one sequence may be (it is one request when
    # max_num_seqs is 1, and positions beyond max_model_len fault in the kernels).
    per_request = cfg.canvas if cfg.mode == "td" else 1
    mnbt = max(
        min(cfg.max_num_batched_tokens, max_len * b_max), per_request * b_max
    )
    kw: dict[str, Any] = dict(
        model=cfg.model,
        max_model_len=max_len,
        max_num_seqs=b_max,
        max_num_batched_tokens=mnbt,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        enable_prefix_caching=False,
        enforce_eager=cfg.eager,
        async_scheduling=bool(cfg.async_scheduling and not cfg.eager),
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
        seed=1000 * cfg.repeat,
    )
    if cfg.revision:
        kw["revision"] = cfg.revision
    for key in (
        "attention_backend",
        "quantization",
        "kv_cache_dtype",
        "moe_backend",
    ):
        if getattr(cfg, key):
            kw[key] = getattr(cfg, key)
    if cfg.mode == "td" and not cfg.early_exit:
        kw["diffusion_config"] = {
            "canvas_length": cfg.canvas,
            "max_denoising_steps": cfg.denoise_steps,
        }
        kw["generation_config"] = td_generation_config_dir(
            cfg.model, cfg.denoise_steps, revision=cfg.revision
        )
    if not cfg.eager:
        # capture graphs at exactly the token counts the points run, so no step is padded
        kw["compilation_config"] = {
            "cudagraph_capture_sizes": sorted(
                {per_request * b for b, _ in cfg.points}
            )
        }
    for k, v in cfg.extra_engine_args.items():
        kw[k] = (
            {**kw[k], **v}
            if isinstance(v, dict) and isinstance(kw.get(k), dict)
            else v
        )
    t0 = time.time()
    llm = LLM(**kw)
    info: dict[str, Any] = {
        "engine_args": {k: v for k, v in kw.items() if k != "model"},
        "load_s": time.time() - t0,
    }
    try:
        vc = llm.llm_engine.vllm_config
        info["cudagraph_mode"] = str(
            getattr(vc.compilation_config, "cudagraph_mode", None)
        )
        info["cudagraph_capture_sizes"] = list(
            getattr(vc.compilation_config, "cudagraph_capture_sizes", []) or []
        )
        info["quantization"] = str(vc.model_config.quantization)
        info["kv_cache_dtype"] = str(vc.cache_config.cache_dtype)
        info["moe_backend"] = str(
            getattr(getattr(vc, "kernel_config", None), "moe_backend", None)
        )
    except AttributeError as e:
        info["config_error"] = str(e)
    return llm, info


def _check_routing_capacity(cfg: RunConfig) -> None:
    """The routing histogram holds a fixed number of steps; refuse windows longer than that before
    the engine is built rather than after the first point.
    """
    from roofscope.engine.vllm.routing_counter import MAX_STEPS

    if not cfg.record_routing:
        return
    if cfg.mode == "td":
        steps = (
            cfg.profiled_canvases + cfg.timed_canvases
        ) * cfg.steps_per_canvas
    else:
        steps = cfg.ar_profiled_steps + cfg.ar_timed_steps
    if steps > MAX_STEPS:
        raise ValueError(
            f"profiled + timed windows are {steps} steps; the routing counter holds {MAX_STEPS}"
        )


def _sync() -> None:
    import torch

    torch.cuda.synchronize()


# ----------------------------------------------------------------------------- the run


def run(cfg: RunConfig) -> list[dict[str, Any]]:
    """Measure every point of `cfg` and write its records to `cfg.out`; returns the records."""
    if not cfg.points:
        log.warning("no points to measure for %s", cfg.out)
        return []
    from roofscope import plugins

    # engine core in this process: the hooks, the routing recorder and the profiler need it
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.update({k: str(v) for k, v in cfg.env.items()})
    _check_routing_capacity(cfg)
    _check_gpu(cfg)
    patch_log = plugins.apply(
        cfg.fixes, "source", cfg.mode
    )  # before vLLM is imported

    import numpy as np
    import torch
    import vllm
    from vllm import SamplingParams  # type: ignore[attr-defined]

    from roofscope.data import prompts
    from roofscope.engine.vllm import hooks, routing_counter
    from roofscope.plugins.dgemma import source_patches

    patch_log += plugins.apply(cfg.fixes, "runtime", cfg.mode)
    if cfg.record_routing:
        patch_log.append(routing_counter.install())
    else:
        routing_counter.set_enabled(False)
    for line in patch_log:
        log.info(line)

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_repo = cfg.tokenizer or cfg.model
    tok_rev = cfg.revision if cfg.tokenizer is None else None
    stream = prompts.token_stream(
        tok_repo, Path(cfg.cache_dir), cfg.prompt_source, revision=tok_rev
    )
    frame = prompts.framer(cfg.prompt_mode, tok_repo, revision=tok_rev)
    moe_log, kv_log = MoEConfigLog(), KVCacheLog()
    moe_logger = logging.getLogger(MoEConfigLog.LOGGER)
    kv_logger = logging.getLogger(KVCacheLog.LOGGER)
    moe_logger.addHandler(moe_log)
    kv_logger.addHandler(kv_log)
    rec = hooks.LabelRecorder(enabled=False)
    try:
        llm, einfo = build_engine(cfg)
        core, runner = _engine_parts(llm)
        n_hooks = 0
        if runner is None:
            raise RuntimeError(
                "no model runner in this process: kernels cannot be labelled nor routing recorded "
                "(is vLLM running the engine core in a child process?)"
            )
        model = runner.model
        if "flags" in cfg.fixes:
            source_patches.check_causal_buffer(runner)
        if cfg.eager:
            hf = getattr(
                getattr(model, "config", None),
                "text_config",
                getattr(model, "config", None),
            )
            # the book's models use the module-name rules; any other model is labelled by class
            num_layers = (
                None
                if cfg.model in BOOK_MODELS
                else int(getattr(hf, "num_hidden_layers", 0)) or None
            )
            n_hooks = hooks.instrument_model(model, rec, num_layers)
        # The logits and the sampler run outside the compiled model, so these two wrappers also
        # label their kernels in production runs, where module hooks cannot be used.
        model.compute_logits = hooks.Labelled(
            model.compute_logits, rec, "lm_head"
        )
        if getattr(runner, "sampler", None) is not None:
            runner.sampler = hooks.Labelled(runner.sampler, rec, "sampler")
        meta_common = {
            "model": cfg.model,
            "revision": cfg.revision,
            "mode": cfg.mode,
            "eager": cfg.eager,
            "vllm": getattr(vllm, "__version__", "unknown"),
            "torch": torch.__version__,
            "gpu": gpu_info(),
            "host": platform.node(),
            "environment": environment(),
            "hooks": n_hooks,
            "runner": type(runner).__name__,
            **einfo,
            "canvas": cfg.canvas,
            "denoise_steps": cfg.denoise_steps,
            "fixes": list(cfg.fixes),
            "patches": patch_log,
            "config": asdict(cfg),
        }
        (out / f"engine_r{cfg.repeat}.json").write_text(
            json.dumps(meta_common, indent=1, default=str)
        )
        S1 = cfg.steps_per_canvas
        results = []
        rr = routing_counter.RECORDER if cfg.record_routing else None
        if cfg.record_routing and rr is None:
            if routing_counter.has_moe_layers(model):
                raise RuntimeError(
                    "the model has MoE layers but the routing counter was not bound"
                )
            log.info("no MoE layer: no routing histogram")
        for B, C in cfg.points:
            tag = f"B{B}_C{C}_r{cfg.repeat}"
            t_point = time.time()
            sp = SamplingParams(
                max_tokens=generation_tokens(cfg),
                ignore_eos=True,
                temperature=1.0,
                detokenize=False,
            )
            ids = [f"{tag}-{i}-{time.time_ns()}" for i in range(B)]
            offset = (
                7919 * B + C + 1_000_003 * cfg.repeat
            )  # different text for every point and repeat
            for rid, toks in zip(
                ids,
                (
                    frame(w)
                    for w in prompts.windows(stream, B, C, offset=offset)
                ),
                strict=True,
            ):
                llm.llm_engine.add_request(rid, {"prompt_token_ids": toks}, sp)
            produced = dict.fromkeys(ids, 0)
            last_tokens: dict[str, Any] = {}

            def step(
                i: int | None = None,
                produced: dict[str, int] = produced,
                last_tokens: dict[str, Any] = last_tokens,
            ) -> Any:
                """One engine step (inside `rs:step#i` when i is given), recording lengths and tokens."""
                if i is None:
                    outs = llm.llm_engine.step()
                else:
                    with torch.profiler.record_function(f"rs:step#{i}"):
                        outs = llm.llm_engine.step()
                for o in outs:
                    if o.request_id in produced:
                        produced[o.request_id] = len(o.outputs[0].token_ids)
                        if cfg.record_tokens:
                            last_tokens[o.request_id] = o.outputs[0].token_ids
                return outs

            # 1. prefill, until every request has produced output (TD: its first canvas)
            need = cfg.canvas if cfg.mode == "td" else 1
            n_pre = 0
            t_pre = time.time()
            while min(produced.values()) < need:
                step()
                n_pre += 1
                if n_pre > 100000:
                    raise RuntimeError("prefill did not finish")
            _sync()
            prefill_s = time.time() - t_pre
            pair = None
            if "attn512" in cfg.fixes and cfg.mode == "td":
                from roofscope.plugins.attn512 import install as pair

                if cfg.eager:  # CUDA graphs route once, at capture
                    pair.STATS["routed"] = 0
            # 2. warm-up
            warm = (
                cfg.warm_canvases * S1
                if cfg.mode == "td"
                else cfg.ar_warm_steps
            )
            for _ in range(warm):
                step()
            _sync()
            sched = getattr(core, "scheduler", None)
            n_running = (
                len(getattr(sched, "running", [])) if sched is not None else -1
            )
            n_waiting = (
                len(getattr(sched, "waiting", [])) if sched is not None else -1
            )
            if rr is not None:
                rr.reset()
            clock_samples = [clocks()]
            # 3. profiled window P (also wall-timed)
            n_prof = (
                cfg.profiled_canvases * S1
                if cfg.mode == "td"
                else cfg.ar_profiled_steps
            )
            rec.drain()
            rec.enabled = True
            trace_path = out / f"{tag}.trace.json.gz"
            tok1 = sum(produced.values())
            ctx0 = C + sum(produced.values()) / len(produced)
            ctx0_min = C + min(produced.values())
            _sync()
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            dts_p = []
            try:
                with prof:
                    tp0 = time.perf_counter()
                    for i in range(n_prof):
                        a = time.perf_counter()
                        step(i)
                        dts_p.append(time.perf_counter() - a)
                    _sync()
                    prof_wall = time.perf_counter() - tp0
            finally:
                rec.enabled = False
                rec.close_open()
            tok_prof = sum(produced.values()) - tok1
            clock_samples.append(clocks())
            # 4. timed window T
            n_timed = (
                cfg.timed_canvases * S1
                if cfg.mode == "td"
                else cfg.ar_timed_steps
            )
            tok0 = sum(produced.values())
            dts = []
            _sync()
            t0 = time.perf_counter()
            for _ in range(n_timed):
                a = time.perf_counter()
                step()
                dts.append(time.perf_counter() - a)
            _sync()
            wall = time.perf_counter() - t0
            tok_timed = sum(produced.values()) - tok0
            ctx1 = C + sum(produced.values()) / len(produced)
            ctx1_min = C + min(produced.values())
            if sched is not None:
                n_running = min(n_running, len(getattr(sched, "running", [])))
                n_waiting = max(n_waiting, len(getattr(sched, "waiting", [])))
            clock_samples.append(clocks())
            routing_steps = None
            if rr is not None:
                hist, n_steps = rr.read()
                routing_steps = n_steps
                # The analysis splits window P from window T at n_prof: one row per forward pass.
                if n_steps != n_prof + n_timed:
                    raise RuntimeError(
                        f"{tag}: {n_steps} routing rows for {n_prof} + {n_timed} steps"
                    )
                if hist.numel() > 0 and int(hist.max()) >= 2**16:
                    raise RuntimeError(
                        f"{tag}: a routing count does not fit the stored uint16"
                    )
                np.savez_compressed(
                    out / f"{tag}.routing.npz",
                    counts=hist.numpy().astype(np.uint16),
                    layer_ids=np.asarray(rr.layer_ids, dtype=np.int32),
                    n_prof=n_prof,
                    n_timed=n_timed,
                    n_steps=n_steps,
                )
            if (
                pair is not None
                and B * cfg.canvas >= pair.MIN_TOKENS
                and pair.STATS["routed"] == 0
            ):
                raise RuntimeError(
                    f"{tag}: attn512 is installed but no call reached the pair "
                    f"kernel; last rejected call: {pair.STATS.get('rejected')}"
                )
            # 5. Nsight Compute window: `ncu --profile-from-start off` records only kernels between
            # cudaProfilerStart and cudaProfilerStop; one spin kernel before each step marks step
            # boundaries so measure/ncu.py labels each step individually.
            ncu_ctx: float | None = None
            if cfg.ncu_steps:
                ncu_ctx0 = C + sum(produced.values()) / len(produced)
                if rr is not None:
                    rr.reset()
                torch.cuda.cudart().cudaProfilerStart()
                for _ in range(cfg.ncu_steps):
                    torch.cuda._sleep(
                        1000
                    )  # launches `spin_kernel`, per-step separator of measure/ncu.py
                    step()
                _sync()
                torch.cuda.cudart().cudaProfilerStop()
                ncu_ctx1 = C + sum(produced.values()) / len(produced)
                ncu_ctx = 0.5 * (ncu_ctx0 + ncu_ctx1)
                if rr is not None:
                    hist, n_steps = rr.read()
                    if n_steps != cfg.ncu_steps:
                        raise RuntimeError(
                            f"{tag}: {n_steps} NCU routing rows for {cfg.ncu_steps} steps"
                        )
                    if hist.numel() > 0 and int(hist.max()) >= 2**16:
                        raise RuntimeError(
                            f"{tag}: an NCU routing count does not fit uint16"
                        )
                    np.savez_compressed(
                        out / f"{tag}.ncu_routing.npz",
                        counts=hist.numpy().astype(np.uint16),
                        layer_ids=np.asarray(rr.layer_ids, dtype=np.int32),
                        n_prof=n_steps,
                        n_timed=0,
                        n_steps=n_steps,
                    )
            prof.export_chrome_trace(str(trace_path))
            records = rec.drain()
            if cfg.record_tokens:
                tokens: dict[str, Any] = {
                    f"req{i}": np.asarray(
                        list(last_tokens.get(rid, [])), dtype=np.int32
                    )
                    for i, rid in enumerate(ids)
                }
                np.savez_compressed(out / f"{tag}.tokens.npz", **tokens)
            for rid in ids:
                llm.llm_engine.abort_request([rid])
            for _ in range(4):
                if not llm.llm_engine.has_unfinished_requests():
                    break
                llm.llm_engine.step()
            if (
                llm.llm_engine.has_unfinished_requests()
            ):  # a leftover request would join the next point
                raise RuntimeError(
                    f"{tag}: requests still unfinished after aborting them"
                )
            res = {
                **{
                    k: meta_common[k]
                    for k in (
                        "model",
                        "revision",
                        "mode",
                        "eager",
                        "vllm",
                        "canvas",
                        "denoise_steps",
                        "fixes",
                    )
                },
                "B": B,
                "C": C,
                "repeat": cfg.repeat,
                "ctx_window": [ctx0, ctx1],
                "ctx_window_min": [ctx0_min, ctx1_min],
                "ncu_ctx": ncu_ctx,
                "prefill_steps": n_pre,
                "prefill_s": prefill_s,
                "running": n_running,
                "waiting": n_waiting,
                "timed": {
                    "steps": n_timed,
                    "wall_s": wall,
                    "tokens": tok_timed,
                    "step_s": dts,
                    "median_step_s": float(np.median(dts)),
                },
                "profiled": {
                    "steps": n_prof,
                    "wall_s": prof_wall,
                    "tokens": tok_prof,
                    "step_s": dts_p,
                },
                "routing_steps": routing_steps,
                "clocks": clock_samples,
                "engine": {
                    k: einfo.get(k)
                    for k in (
                        "engine_args",
                        "cudagraph_mode",
                        "quantization",
                        "kv_cache_dtype",
                        "moe_backend",
                    )
                },
                "moe_kernel_config": list(moe_log.messages),
                "kv_cache_tokens": kv_log.tokens,
                "trace": trace_path.name,
                "records": records,
                "point_s": time.time() - t_point,
            }
            (out / f"{tag}.json").write_text(json.dumps(res, default=str))
            log.info(
                "%s %s %s: %.0f tok/s, %.2f ms/step (profiled %.2f), prefill %.1fs, running %d waiting %d",
                cfg.mode,
                "eager" if cfg.eager else "graph",
                tag,
                tok_timed / wall,
                1e3 * wall / n_timed,
                1e3 * prof_wall / n_prof,
                prefill_s,
                n_running,
                n_waiting,
            )
            results.append(res)
        return results
    finally:
        rec.remove_hooks()
        moe_logger.removeHandler(moe_log)
        kv_logger.removeHandler(kv_log)


def main(argv: list[str] | None = None) -> None:
    """`python -m roofscope.engine.vllm.bench RUN.json`: one run from a JSON RunConfig."""
    import argparse

    logging.basicConfig(level=logging.INFO, format="[roofscope] %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="JSON file with RunConfig fields")
    a = ap.parse_args(argv)
    run(RunConfig.from_dict(json.loads(Path(a.config).read_text())))


if __name__ == "__main__":
    main()
