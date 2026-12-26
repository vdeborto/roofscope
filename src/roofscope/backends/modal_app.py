"""Run roofscope's GPU work on Modal (https://modal.com).

    modal run src/roofscope/backends/modal_app.py::run --config examples/book/ar_lo.yaml
    modal run src/roofscope/backends/modal_app.py::fetch --name gemma4-26b-a4b-ar-fp8-lo
    modal run src/roofscope/backends/modal_app.py::ceilings --gpu h200
    modal run src/roofscope/backends/modal_app.py::sweep_pilot --gpu h200
    modal run src/roofscope/backends/modal_app.py::sweep --gpu h200
    modal run src/roofscope/backends/modal_app.py::ncu --config CONFIG --batch 8 --context 4096
    modal run src/roofscope/backends/modal_app.py::selftest --name sampler
    modal run src/roofscope/backends/modal_app.py::inspect --model Qwen/Qwen3-30B-A3B
    modal run src/roofscope/backends/modal_app.py::download --model google/gemma-4-26B-A4B-it

The GPU of a run is the config's `hardware.gpu` (`run`, `ncu`), or the `--gpu` option (`ceilings`,
`sweep_pilot`, `sweep`, `selftest`, `inspect`; default h200). Modal is asked for exactly that GPU
(`MODAL_GPU`), and every GPU function checks the device before doing anything
(`roofscope.engine.gpu.require`). `run --dry` prints the engine runs without starting any.

Outputs go to the Modal volume `roofscope-results` under `/results/<name>`; `fetch` copies one
directory into `runs/<name>` locally. Ceilings and self-tests are also written to `runs/ceilings`
and `runs/selftests`. Model weights are cached on the volume `roofscope-hf-cache`; `download` fills
it from a CPU container, so GPU time is not spent downloading. Tokenised prompts are cached on
`roofscope-prompts`. The environment variables `ROOFSCOPE_RESULTS_VOLUME`, `ROOFSCOPE_HF_VOLUME` and
`ROOFSCOPE_PROMPT_VOLUME` name other volumes. Gated models need a Modal secret named `huggingface`
holding `HF_TOKEN`; set `ROOFSCOPE_HF_SECRET=1` to attach it.
"""

from __future__ import annotations

import contextlib
import inspect as pyinspect
import json
import os
import subprocess
import time
from pathlib import Path, PurePosixPath
from typing import Any

import modal

# the repository root on the local machine (inside a container this file sits in /root)
REPO = (
    Path(__file__).resolve().parents[3] if modal.is_local() else Path("/root")
)
VLLM_VERSION = "0.28.0"
#: the config's GPU names -> Modal's. Modal may serve a plain "H100" request on an H200; the "!" suffix asks for exactly that GPU. Every GPU function also checks the device
#: (`roofscope.engine.gpu.require`).
MODAL_GPU = {
    "h200": "H200",
    "h100": "H100!",
    "b200": "B200",
    "a100": "A100-80GB",
}
#: the GPU the functions are defined on (a config name); calls choose theirs with `with_options`
GPU_KEY = os.environ.get("ROOFSCOPE_GPU", "h200").lower()
if GPU_KEY not in MODAL_GPU:
    raise ValueError(
        f"unknown ROOFSCOPE_GPU={GPU_KEY!r}; expected one of {sorted(MODAL_GPU)}"
    )
GPU = MODAL_GPU[GPU_KEY]
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .apt_install("git", "curl")
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}",
        "hf_transfer",
        "scipy",
        "datasets",
        "pyyaml",
        "pydantic",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "PYTHONPATH": "/root/src",
        }
    )
    .add_local_dir(
        REPO / "src" / "roofscope",
        "/root/src/roofscope",
        ignore=["**/__pycache__"],
    )
)
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "huggingface_hub[hf_transfer]",
        "tokenizers",
        "transformers",
        "datasets",
        "numpy",
        "pydantic",
        "pyyaml",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/root/src"})
    .add_local_dir(
        REPO / "src" / "roofscope",
        "/root/src/roofscope",
        ignore=["**/__pycache__"],
    )
)

#: where the GPU functions look for tokenised prompt streams
PROMPT_CACHE = "/prompts"

app = modal.App("roofscope")
hf_cache = modal.Volume.from_name(
    os.environ.get("ROOFSCOPE_HF_VOLUME", "roofscope-hf-cache"),
    create_if_missing=True,
)
results = modal.Volume.from_name(
    os.environ.get("ROOFSCOPE_RESULTS_VOLUME", "roofscope-results"),
    create_if_missing=True,
)
prompt_cache = modal.Volume.from_name(
    os.environ.get("ROOFSCOPE_PROMPT_VOLUME", "roofscope-prompts"),
    create_if_missing=True,
)
VOLS: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    "/root/.cache/huggingface": hf_cache,
    "/results": results,
    PROMPT_CACHE: prompt_cache,
}
HF_SECRET = (
    [modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])]
    if os.environ.get("ROOFSCOPE_HF_SECRET")
    else []
)


def _gpu_function(timeout: int) -> Any:
    return app.function(
        image=image,
        gpu=GPU,
        timeout=timeout,
        volumes=VOLS,
        single_use_containers=True,
        secrets=HF_SECRET,
    )


def _run_module(args: list[str]) -> dict[str, Any]:
    """Run `python -m <args>` in the container and parse its last `RESULT <json>` line."""
    p = subprocess.run(
        ["python", "-m", *args], capture_output=True, text=True, cwd="/root"
    )
    result = None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            result = json.loads(line[7:])
    out: dict[str, Any] = {"result": result}
    if result is None:
        out["stdout"], out["stderr"] = p.stdout[-6000:], p.stderr[-8000:]
    return out


# ----------------------------------------------------------------------------- GPU functions


@_gpu_function(timeout=4 * 3600)
def bench(run_config: dict[str, Any]) -> dict[str, Any]:
    """One engine run (`roofscope.engine.run_config.RunConfig`)."""
    import logging
    import traceback

    from roofscope.engine.vllm import bench as b

    logging.basicConfig(level=logging.INFO, format="[roofscope] %(message)s")
    t0 = time.time()
    run_config = {
        **run_config,
        "cache_dir": run_config.get("cache_dir", PROMPT_CACHE),
    }
    err, records = None, []
    try:
        records = b.run(b.RunConfig.from_dict(run_config))
    except Exception:  # report the failure and keep what was written
        err = traceback.format_exc()
        print(err, flush=True)
    finally:
        results.commit()
    summary = [
        {k: r.get(k) for k in ("mode", "eager", "B", "C", "repeat")}
        | {"ms_step": 1e3 * r["timed"]["wall_s"] / r["timed"]["steps"]}
        for r in records
    ]
    return {
        "out": run_config["out"],
        "points": summary,
        "error": err,
        "gpu_s": time.time() - t0,
    }


@_gpu_function(timeout=3 * 3600)
def bench_under_ncu(run_config: dict[str, Any]) -> dict[str, Any]:
    """One eager run under Nsight Compute: every kernel of its `ncu_steps` windows, with its DRAM
    bytes (`roofscope.measure.ncu`). `--clock-control none` is needed on Modal, which does not let
    a container lock the clocks.
    """
    from roofscope.engine.gpu import require
    from roofscope.measure.ncu import NCU_FLAGS

    require(run_config.get("gpu"))
    t0 = time.time()
    out = Path(run_config["out"])
    out.mkdir(parents=True, exist_ok=True)
    cfg_file = out / "run_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                **run_config,
                "cache_dir": run_config.get("cache_dir", PROMPT_CACHE),
            }
        )
    )
    p = subprocess.run(
        [
            "ncu",
            *NCU_FLAGS,
            "--log-file",
            str(out / "ncu.csv"),
            "python",
            "-m",
            "roofscope.engine.vllm.bench",
            str(cfg_file),
        ],
        capture_output=True,
        text=True,
        cwd="/root",
    )
    results.commit()
    return {
        "out": str(out),
        "rc": p.returncode,
        "stderr": p.stderr[-6000:],
        "gpu_s": time.time() - t0,
    }


@_gpu_function(timeout=3600)
def ceilings_run(expected: str, which: str) -> dict[str, Any]:
    """Measure GPU compute and bandwidth ceilings and save the results."""
    from roofscope.engine.gpu import require

    require(expected)
    t0 = time.time()
    out = _run_module(["roofscope.measure.ceilings", which])
    d = Path("/results/ceilings")
    d.mkdir(parents=True, exist_ok=True)
    gpu_name = str((out.get("result") or {}).get("gpu", GPU)).replace(" ", "_")
    (d / f"{gpu_name}_{which}.json").write_text(json.dumps(out, default=str))
    results.commit()
    return {**out, "which": which, "gpu_s": time.time() - t0}


@_gpu_function(timeout=3600)
def sweep_pilot_run(
    expected: str, thermal_warmup: float = 30.0
) -> dict[str, Any]:
    """Run the burst/sustained timing pilot (`roofscope.measure.sweep`), about 12 minutes."""
    from roofscope.engine.gpu import require
    from roofscope.measure.sweep import run_pilot

    require(expected)
    t0 = time.time()
    res = run_pilot(thermal_warmup_s=thermal_warmup)
    d = Path("/results/sweep")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{expected}_pilot.json").write_text(json.dumps(res, default=str))
    results.commit()
    return {"result": res, "gpu_s": time.time() - t0}


@_gpu_function(timeout=2 * 3600)
def sweep_run(
    expected: str,
    params_dict: dict[str, Any],
    spread: bool = False,
    tag: str = "",
    pilot_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the unified burst/sustained sweep (or its 20-case spread subset)."""
    from roofscope.engine.gpu import require
    from roofscope.measure.sweep import SweepParams, run_sweep

    require(expected)
    t0 = time.time()
    suffix = tag or ("spread" if spread else "sweep")
    d = Path("/results/sweep")
    d.mkdir(parents=True, exist_ok=True)
    jsonl = d / f"{expected}_{suffix}.jsonl"
    res = run_sweep(
        SweepParams(**params_dict),
        spread_only=spread,
        jsonl_path=jsonl,
        on_commit=results.commit,
        pilot_meta=pilot_meta,
    )
    (d / f"{expected}_{suffix}.json").write_text(json.dumps(res, default=str))
    results.commit()
    return {"result": res, "gpu_s": time.time() - t0}


@_gpu_function(timeout=3600)
def selftest_run(expected: str, name: str, arg: str = "") -> dict[str, Any]:
    """Run a plugin self-test on the configured Modal GPU."""
    from roofscope.engine.gpu import require

    require(expected)
    t0 = time.time()
    out = _run_module(
        ["roofscope.plugins.selftest", name, *([arg] if arg else [])]
    )
    return {**out, "name": name, "gpu_s": time.time() - t0}


@_gpu_function(timeout=3600)
def inspect_run(expected: str, model: str, args_json: str) -> dict[str, Any]:
    """Inspect a model's module structure with dummy weights on the GPU."""
    from roofscope.engine.gpu import require

    require(expected)
    t0 = time.time()
    out = _run_module(["roofscope.engine.vllm.inspect", model, args_json])
    return {**out, "model": model, "gpu_s": time.time() - t0}


@app.function(
    image=cpu_image,
    timeout=3 * 3600,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=HF_SECRET,
)
def download_weights(model: str, revision: str | None = None) -> str:
    """Download model weights from Hugging Face into the cache volume."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        model,
        revision=revision,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.model",
            "*.txt",
            "*.jinja",
        ],
    )
    hf_cache.commit()
    return path


@app.function(
    image=cpu_image,
    timeout=3 * 3600,
    volumes={"/root/.cache/huggingface": hf_cache, PROMPT_CACHE: prompt_cache},
    secrets=HF_SECRET,
)
def prepare_prompts(
    tokenizer: str, source: str, revision: str | None = None
) -> int:
    """Tokenize a workload's prompt stream on a CPU container, so that GPU time is not spent on it."""
    from roofscope.data import prompts

    stream = prompts.token_stream(
        tokenizer, Path(PROMPT_CACHE), source, revision=revision
    )
    prompt_cache.commit()
    return len(stream)


@app.function(image=cpu_image, timeout=3600, volumes={"/results": results})
def pack(name: str) -> bytes:
    """Archive a result directory under /results as a gzipped tarball."""
    import io
    import tarfile

    if not name or name.startswith("/") or ".." in Path(name).parts:
        raise ValueError(f"invalid result directory name: {name!r}")
    root = Path("/results").resolve()
    target = (root / name).resolve()
    if root not in target.parents:
        raise ValueError(f"path escapes /results: {name!r}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(str(target), arcname=name)
    return buf.getvalue()


# ----------------------------------------------------------------------------- local entry points


def feasible_runs(cfg: Any, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The engine runs without the points that do not fit in GPU memory."""
    dropped = _infeasible(cfg)
    for r in runs:
        r["points"] = [p for p in r["points"] if tuple(p) not in dropped]
    runs = [r for r in runs if r["points"]]
    if not runs:
        raise SystemExit(f"no feasible points left for {cfg.name}")
    return runs


def launch(
    cfg: Any,
    runs: list[dict[str, Any]],
    bench_fn: Any,
    prepare_fn: Any,
    root: str,
) -> None:
    """Tokenise the prompts on a CPU container, then measure every run in a container of its own.

    A run that fails is reported and does not stop the others; an interruption cancels the
    containers still running. Outputs go to `/results/<root>/<run name>`.
    """
    gpu = MODAL_GPU[cfg.hardware.gpu]
    prep_keys = {
        (
            r["tokenizer"],
            r["prompt_source"],
            r.get("revision") if cfg.model.tokenizer is None else None,
        )
        for r in runs
    }
    for tokenizer, source, rev in prep_keys:
        tokens = prepare_fn.remote(tokenizer, source, rev)
        print(
            f"[prepare] {source} with {tokenizer}: {tokens:,} tokens",
            flush=True,
        )
    pending = {}
    for r in runs:
        name = r.pop("name")
        r["out"] = f"/results/{root}/{name}"
        pending[f"{name}_r{r['repeat']}"] = bench_fn.with_options(
            gpu=gpu
        ).spawn(r)
    failed = False
    try:
        for name in list(pending):
            try:
                res = pending[name].get()
            except Exception as e:
                failed = True
                print(f"[{name}] FAILED: {e}", flush=True)
                del pending[name]
                continue
            del pending[name]
            if res.get("error"):
                failed = True
                print(f"[{name}] ERROR:\n{res['error']}", flush=True)
            print(
                json.dumps(
                    {k: v for k, v in res.items() if k != "error"}, default=str
                )[:3000],
                flush=True,
            )
    finally:  # interrupted (Ctrl-C, lost connection): cancel the containers still running
        for handle in pending.values():
            with contextlib.suppress(Exception):
                handle.cancel()
    if failed:
        raise SystemExit(1)


@app.local_entrypoint()
def run(
    config: str, only: str = "", dry: bool = False, extra_repeat: int = -1
) -> None:
    """Every engine run of an evaluation config, one container each; `only` = graph or eager.
    `extra_repeat` = k runs one more graph repeat with index k only (its own prompts and seed),
    for points whose repeats disagree.
    """
    from roofscope.config import load_config

    cfg = load_config(config)
    if extra_repeat >= 0 and only and only != "graph":
        raise SystemExit(
            f"extra_repeat={extra_repeat} conflicts with only={only!r}"
        )
    runs = [r for r in cfg.runs() if not only or r["name"].endswith(f"_{only}")]
    if extra_repeat >= 0:
        graph = next(r for r in cfg.runs() if r["name"].endswith("_graph"))
        runs = [{**graph, "repeat": extra_repeat}]
    if not runs:
        raise SystemExit(f"no runs matched only={only!r} in {config}")
    runs = feasible_runs(cfg, runs)
    if dry:
        print(json.dumps(runs, indent=1, default=str))
        return
    launch(cfg, runs, bench, prepare_prompts, root=cfg.name)


def _infeasible(cfg: Any) -> set[tuple[int, int]]:
    """The points whose caches do not fit next to the weights (`roofscope.planning`); they would
    only produce partial points after a long prefill.
    """
    from roofscope.models import resolve
    from roofscope.planning import infeasible_points

    model, _ = resolve(
        cfg.model.id,
        cfg.decoder.mode,
        revision=cfg.model.revision,
        weights=cfg.precision.weights,
    )
    dropped = set(infeasible_points(cfg, model))
    for B, C in sorted(dropped):
        print(
            f"[plan] skipping B={B} C={C}: weights and caches exceed the engine's memory",
            flush=True,
        )
    return dropped


@app.local_entrypoint()
def ncu(config: str, batch: int, context: int, steps: int = 1) -> None:
    """Nsight Compute byte counts of one point of an evaluation, in eager mode."""
    from roofscope.config import load_config

    cfg = load_config(config)
    runs = cfg.runs()
    eager = next(
        (r for r in runs if r["name"].endswith("_eager")),
        {**runs[0], "eager": True, "repeat": 0},
    )
    eager = {k: v for k, v in eager.items() if k != "name"}
    run_config = {
        **eager,
        "points": [(batch, context)],
        "ncu_steps": steps,
        "record_tokens": False,
        "out": f"/results/{cfg.name}/{cfg.name}_ncu_B{batch}_C{context}",
    }
    r = bench_under_ncu.with_options(gpu=MODAL_GPU[cfg.hardware.gpu]).remote(
        run_config
    )
    print(json.dumps(r, default=str)[:3000])
    if r.get("rc", 0) != 0:
        raise SystemExit(r["rc"])


@app.local_entrypoint()
def ceilings(which: str = "all", gpu: str = "h200") -> None:
    """The empirical ceilings of one GPU (`gpu`: h200, h100, b200, a100) -> runs/ceilings."""
    r = ceilings_run.with_options(gpu=MODAL_GPU[gpu]).remote(gpu, which)
    dest = REPO / "runs" / "ceilings"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{gpu}_{which}.json").write_text(
        json.dumps(r, default=str, indent=1)
    )
    print(json.dumps(r, default=str)[:3000])


@app.local_entrypoint()
def sweep_pilot(gpu: str = "h200", thermal_warmup: float = 30.0) -> None:
    """Run the burst/sustained pilot on Modal -> runs/ceilings.

    About 12 minutes of GPU time, about 23 if Phase 2 must be rerun with the pre-roll.
    """
    r = sweep_pilot_run.with_options(gpu=MODAL_GPU[gpu]).remote(
        gpu, thermal_warmup
    )
    dest = REPO / "runs" / "ceilings"
    dest.mkdir(parents=True, exist_ok=True)
    out_file = dest / f"{gpu}_pilot.json"
    out_file.write_text(json.dumps(r, default=str, indent=1))
    res = r.get("result") or {}
    summary = {
        "file": str(out_file),
        "identity": res.get("identity"),
        "analyses": res.get("analyses"),
        "recommended": res.get("recommended"),
        "phase2_rerun_with_pre_roll": res.get("phase2_rerun_with_pre_roll"),
        "capture_tests": res.get("capture_tests"),
        "seconds": res.get("seconds"),
    }
    print(json.dumps(summary, indent=2, default=str))


@app.local_entrypoint()
def sweep(
    gpu: str = "h200",
    pilot: str = "",
    no_pilot: bool = False,
    force: bool = False,
    g_burst: float | None = None,
    g_sustained: float | None = None,
    lead_in: float | None = None,
    tail: float | None = None,
    pre_roll_gb: float | None = None,
    thermal_warmup: float | None = None,
    seed: int | None = None,
    spread: bool = True,
    spread_only: bool = False,
) -> None:
    """Run the unified burst/sustained sweep on Modal (+ concurrent spread GPU).

    By default, loads timing parameters from `runs/ceilings/<gpu>_pilot.json`
    (or `--pilot PATH`) and refuses to start if `recommended.ok` is False unless
    `--force` is passed. Pass `--no-pilot` to use defaults / explicit flags only.
    """
    from dataclasses import asdict

    from roofscope.core.hardware import sweep_summary
    from roofscope.measure.sweep import SweepParams, params_from_pilot

    dest = REPO / "runs" / "ceilings"
    dest.mkdir(parents=True, exist_ok=True)
    overrides = {
        "g_burst": g_burst,
        "g_sustained": g_sustained,
        "lead_in": lead_in,
        "tail_s": tail,
        "pre_roll_gb": pre_roll_gb,
        "thermal_warmup_s": thermal_warmup,
        "seed": seed,
    }
    pilot_meta: dict[str, Any] | None = None
    if no_pilot:
        params = SweepParams(
            **{k: v for k, v in overrides.items() if v is not None}
        )
    else:
        pilot_path = Path(pilot) if pilot else dest / f"{gpu}_pilot.json"
        if not pilot_path.exists():
            raise SystemExit(
                f"pilot file not found: {pilot_path}; run sweep_pilot first or pass --no-pilot"
            )
        try:
            params, pilot_meta = params_from_pilot(
                pilot_path, force=force, overrides=overrides
            )
        except ValueError as e:
            raise SystemExit(str(e)) from e

    params_dict = asdict(params)
    modal_gpu = MODAL_GPU[gpu]

    if spread_only:
        r_b = sweep_run.with_options(gpu=modal_gpu).remote(
            gpu, params_dict, True, "sweep_b", pilot_meta
        )
        (dest / f"{gpu}_sweep_b.json").write_text(
            json.dumps(r_b, default=str, indent=1)
        )
        print(f"wrote {dest / f'{gpu}_sweep_b.json'}")
        return

    fn = sweep_run.with_options(gpu=modal_gpu)
    h_main = fn.spawn(gpu, params_dict, False, "sweep", pilot_meta)
    h_spread = (
        fn.spawn(gpu, params_dict, True, "sweep_b", pilot_meta)
        if spread
        else None
    )
    r_spread: dict[str, Any] | None = None
    spread_error: str | None = None
    try:
        if h_spread is not None:
            try:
                r_spread = h_spread.get()
            except Exception as exc:
                # A failure in the 20-case spread control must never cancel the main sweep.
                spread_error = f"{type(exc).__name__}: {exc}"
                print(
                    f"[warn] spread container failed (main sweep continues): {spread_error}",
                    flush=True,
                )
        r_main = h_main.get()
    except BaseException:
        for h in (h_main, h_spread):
            if h is not None:
                with contextlib.suppress(Exception):
                    h.cancel()
        raise

    (dest / f"{gpu}_sweep.json").write_text(
        json.dumps(r_main, default=str, indent=1)
    )
    if r_spread is not None:
        (dest / f"{gpu}_sweep_b.json").write_text(
            json.dumps(r_spread, default=str, indent=1)
        )
    summary = sweep_summary(
        r_main["result"],
        r_spread["result"] if r_spread is not None else None,
    )
    print(
        json.dumps(
            {
                "pilot": pilot_meta,
                "burst_ceilings": summary["burst_ceilings"],
                "sustained_references": summary["sustained_references"],
                "spread": {
                    k: v
                    for k, v in (summary["spread"] or {}).items()
                    if k != "cases"
                }
                if summary["spread"]
                else None,
                "spread_error": spread_error,
            },
            indent=2,
            default=str,
        )
    )
    if summary["spread"] and not summary["spread"]["distinct_gpus"]:
        print(
            "[warn] spread container landed on the same GPU UUID; re-run with --spread-only",
            flush=True,
        )


@app.local_entrypoint()
def selftest(name: str, arg: str = "", gpu: str = "h200") -> None:
    """Run a plugin self-test on Modal and save the report locally."""
    tag = f"{name}{'_' + arg if arg else ''}"
    r = selftest_run.with_options(gpu=MODAL_GPU[gpu]).remote(gpu, name, arg)
    dest = REPO / "runs" / "selftests"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{tag}_{gpu}.json").write_text(
        json.dumps(
            {k: v for k, v in r.items() if k != "stdout"}, indent=1, default=str
        )
    )
    print(json.dumps(r, default=str)[:6000])


@app.local_entrypoint()
def inspect(model: str, args: str = "{}", gpu: str = "h200") -> None:
    """The model's structure from the engine with dummy weights (`roofscope.engine.vllm.inspect`)."""
    r = inspect_run.with_options(gpu=MODAL_GPU[gpu]).remote(gpu, model, args)
    dest = REPO / "src" / "roofscope" / "resources" / "structures"
    dest.mkdir(parents=True, exist_ok=True)
    if r.get("result"):
        (dest / f"{model.replace('/', '__')}.json").write_text(
            json.dumps(r["result"], indent=1)
        )
    print(json.dumps(r, default=str)[:4000])


@app.local_entrypoint()
def download(model: str, revision: str = "") -> None:
    """Download model weights to the Modal Hugging Face cache volume."""
    print(download_weights.remote(model, revision or None))


@app.local_entrypoint()
def fetch(name: str) -> None:
    """Download and extract a result directory from Modal into runs/."""
    import io
    import tarfile

    data = pack.remote(name)
    dest = REPO / "runs"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        if "filter" in pyinspect.signature(tar.extractall).parameters:
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)
    print(f"fetched {len(data) / 1e6:.1f} MB into {dest / name}")
