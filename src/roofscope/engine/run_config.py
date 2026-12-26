"""One engine run, as the GPU container receives it.

`roofscope.config.EvalConfig.runs()` expands an evaluation into such runs (one per repeat in graph
mode, one eager reference); both engines' bench loops (`engine/vllm/bench.py`,
`engine/sglang/bench.py`) take one and measure every point of it. Window lengths count engine steps
for AR and canvases for TD.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _default_cache_dir() -> str:
    return str(Path.home() / ".cache" / "roofscope")


@dataclass
class RunConfig:
    """One engine run: one model, one decoder, one execution mode, one repeat, many points."""

    model: str
    mode: str  # 'ar' | 'td'
    points: list[tuple[int, int]]  # (B, C)
    out: str  # output directory
    revision: str | None = None  # Hugging Face commit hash, if pinned
    eager: bool = False  # eager mode labels kernels; graph mode (CUDA graphs) is production
    canvas: int = 256  # TD: positions per canvas
    denoise_steps: int = 14  # TD: denoising passes per canvas
    early_exit: bool = (
        False  # TD: the model's own schedule (variable passes per canvas)
    )
    warm_canvases: int = 2
    profiled_canvases: int = 3
    timed_canvases: int = 3
    ar_warm_steps: int = (
        1488  # AR context at the window centre equals TD's (C + 1536)
    )
    ar_profiled_steps: int = 48
    ar_timed_steps: int = 48
    gpu: str | None = (
        None  # the GPU the config asks for (h200, h100, b200, a100); checked at start
    )
    gpu_memory_utilization: float = 0.90
    max_num_batched_tokens: int = 16384
    attention_backend: str | None = None
    quantization: str | None = None  # e.g. 'fp8' (online, per-tensor weights)
    kv_cache_dtype: str | None = None  # e.g. 'fp8'
    moe_backend: str | None = (
        None  # e.g. 'triton', 'cutlass', 'flashinfer_cutlass'
    )
    fixes: list[str] = field(default_factory=list)  # roofscope.plugins to apply
    record_routing: bool = True
    record_tokens: bool = True
    ncu_steps: int = 0  # > 0: after the timed window, this many steps bracketed for Nsight Compute
    repeat: int = 0  # repeat index: shifts the prompt windows and the seed
    tokenizer: str | None = (
        None  # tokenizer of the prompt stream; default: the model's
    )
    prompt_mode: str = (
        "essay"  # how a window becomes a prompt (roofscope.data.prompts.framer)
    )
    prompt_source: str = (
        "pg19-test"  # workload: pg19-test | sharegpt | instructcoder
    )
    cache_dir: str = field(
        default_factory=_default_cache_dir
    )  # tokenised prompt stream cache
    prefill_headroom: int = (
        6144  # extra tokens a request may generate while the others prefill
    )
    async_scheduling: bool = True  # production setting; only used by graph runs
    extra_engine_args: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(
        default_factory=dict
    )  # set before vLLM is imported

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        """Build a RunConfig from a serialized dictionary."""
        d = {k: v for k, v in d.items() if k != "name"}
        d["points"] = [tuple(p) for p in d["points"]]
        return cls(**d)

    @property
    def steps_per_canvas(self) -> int:
        """Return engine steps per canvas (denoise steps plus one)."""
        return self.denoise_steps + 1
