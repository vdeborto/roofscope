"""Run the SGLang engine on Modal, next to `modal_app.py`.

    modal run src/roofscope/backends/modal_sglang.py::run --config CONFIG

SGLang 0.5.23 and vLLM 0.28 pin different versions of torch and flashinfer, so the two engines need
separate images; this file defines SGLang's image and app, and shares the volumes, the prompt cache
and the launch loop of `modal_app.py`.

`run` measures every engine run of an evaluation config with `roofscope.engine.sglang.bench`.
The config's `engine` section is read as for vLLM: its `args` go to SGLang's `ServerArgs`
unchanged, and `gpu_memory_utilization`, `async_scheduling` and the vLLM version are not used.
Outputs go to `/results/sglang-<config name>/<run name>`;
`modal_app.py::fetch --name sglang-<config name>` copies them into `runs/`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path, PurePosixPath
from typing import Any

import modal

# the repository root on the local machine (inside a container this file sits in /root)
REPO = (
    Path(__file__).resolve().parents[3] if modal.is_local() else Path("/root")
)
MODAL_GPU = {
    "h200": "H200",
    "h100": "H100!",
    "b200": "B200",
    "a100": "A100-80GB",
}
GPU_KEY = os.environ.get("ROOFSCOPE_GPU", "h200").lower()
if GPU_KEY not in MODAL_GPU:
    raise ValueError(
        f"unknown ROOFSCOPE_GPU={GPU_KEY!r}; expected one of {sorted(MODAL_GPU)}"
    )
GPU = MODAL_GPU[GPU_KEY]
SGLANG_VERSION = "0.5.23"
#: where the GPU functions look for tokenised prompt streams, as in `modal_app.py`
PROMPT_CACHE = "/prompts"

image = (
    # the wheels need glibc >= 2.34 (manylinux_2_34): Ubuntu 22.04 has 2.35
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .apt_install("git", "curl", "libnuma1")
    # flash-attn-4, a dependency, is only published as pre-releases; every other package stays stable
    .uv_pip_install(
        f"sglang=={SGLANG_VERSION}",
        "hf_transfer",
        "pyyaml",
        "pydantic",
        extra_options="--prerelease=if-necessary-or-explicit",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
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
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/root/src"})
    .add_local_dir(
        REPO / "src" / "roofscope",
        "/root/src/roofscope",
        ignore=["**/__pycache__"],
    )
)

app = modal.App("roofscope-sglang")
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


@app.function(
    image=image,
    gpu=GPU,
    timeout=4 * 3600,
    volumes=VOLS,
    single_use_containers=True,
    secrets=HF_SECRET,
)
def bench(run_config: dict[str, Any]) -> dict[str, Any]:
    """One engine run (`roofscope.engine.run_config.RunConfig` fields) with the SGLang loop."""
    import logging
    import traceback

    from roofscope.engine.run_config import RunConfig
    from roofscope.engine.sglang import bench as sglang_bench

    logging.basicConfig(level=logging.INFO, format="[roofscope] %(message)s")
    t0 = time.time()
    run_config = {
        **run_config,
        "cache_dir": run_config.get("cache_dir", PROMPT_CACHE),
    }
    err, records = None, []
    try:
        records = sglang_bench.run(RunConfig.from_dict(run_config))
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


@app.function(
    image=cpu_image,
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache, PROMPT_CACHE: prompt_cache},
    secrets=HF_SECRET,
)
def prompt_stream(
    tokenizer: str, source: str, revision: str | None = None
) -> int:
    """Tokenise a workload with `tokenizer` into the prompt cache (CPU only); returns its tokens."""
    from roofscope.data import prompts

    stream = prompts.token_stream(
        tokenizer, Path(PROMPT_CACHE), source, revision=revision
    )
    prompt_cache.commit()
    return len(stream)


# ----------------------------------------------------------------------------- local entry points


@app.local_entrypoint()
def run(config: str, only: str = "", dry: bool = False) -> None:
    """Every engine run of an evaluation config, one container each; `only` = graph or eager."""
    from roofscope.backends.modal_app import feasible_runs, launch
    from roofscope.config import load_config

    cfg = load_config(config)
    runs = [r for r in cfg.runs() if not only or r["name"].endswith(f"_{only}")]
    if not runs:
        raise SystemExit(f"no runs matched only={only!r} in {config}")
    runs = feasible_runs(cfg, runs)
    if dry:
        print(json.dumps(runs, indent=1, default=str))
        return
    launch(cfg, runs, bench, prompt_stream, root=f"sglang-{cfg.name}")
