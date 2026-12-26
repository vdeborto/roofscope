"""The evaluation config: what to measure, written as one YAML file.

An evaluation measures one model with one decoder over a grid of points (batch B, context C) on one
GPU. Example (part of the book's AR grid, `examples/book/ar_lo.yaml`):

    name: gemma4-26b-a4b-ar-fp8
    model: {id: google/gemma-4-26B-A4B-it}
    decoder: {mode: ar}
    data: {framing: essay}
    grid: {batch: [1, 2, 4, 8], context: [1024, 4096], repeats: 3}
    windows: {warm: 976, profiled: 48, timed: 48}
    precision: {weights: fp8}
    hardware: {gpu: h200}

`load_config` reads and validates such a file; unknown fields are errors. `EvalConfig.runs`
expands it into the engine-level runs (`roofscope.engine.run_config.RunConfig`): one graph-mode
run per repeat, plus one eager run that labels their kernels.

Window lengths count engine steps for AR and canvases for TD (a canvas is S + 1 steps).
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(_Strict):
    """The checkpoint to serve."""

    id: str = Field(description="Hugging Face id or local path")
    revision: str | None = Field(
        default=None, description="commit hash; recorded in every output"
    )
    tokenizer: str | None = Field(
        default=None,
        description="tokenizer of the prompt stream; default: the model's",
    )


class DecoderSpec(_Strict):
    """The decoder: autoregressive (AR) or DiffusionGemma's block diffusion (TD)."""

    mode: Literal["ar", "td"] = Field(
        description="ar: one token per sequence per step; td: canvases of b positions"
    )
    canvas: int = Field(
        default=256, gt=0, description="TD: positions per canvas, b"
    )
    denoise_steps: int = Field(
        default=14, gt=0, description="TD: denoising passes per canvas, S"
    )
    early_exit: bool = Field(
        default=False,
        description="TD: use the model's own schedule (variable passes per canvas)",
    )


class DataSpec(_Strict):
    """Prompts: windows of exactly C tokens of real text, framed as a request."""

    source: Literal["pg19-test", "sharegpt", "instructcoder"] = Field(
        default="pg19-test",
        description="workload (roofscope.data.prompts.SOURCES)",
    )
    framing: Literal[
        "raw", "bos", "chat", "chatlong", "essay", "conversation", "code"
    ] = Field(
        default="essay",
        description="how a window becomes a prompt (roofscope.data.prompts.framer)",
    )


class GridSpec(_Strict):
    """The measured points (B, C): the product of `batch` and `context`, or explicit `points`."""

    batch: list[int] = Field(default_factory=list, description="batch sizes B")
    context: list[int] = Field(
        default_factory=list, description="prompt lengths C in tokens"
    )
    points: list[tuple[int, int]] | None = Field(
        default=None,
        description="explicit (B, C) points instead of the product",
    )
    exclude: list[tuple[int, int]] = Field(
        default_factory=list,
        description="(B, C) points left out of the product",
    )
    repeats: int = Field(
        default=3,
        ge=1,
        description="graph-mode runs per point, each on its own prompts",
    )

    def expanded(self) -> list[tuple[int, int]]:
        """The points in measurement order: context-major, batch-minor."""
        if self.points is not None:
            return [(int(b), int(c)) for b, c in self.points]
        excluded = {(int(b), int(c)) for b, c in self.exclude}
        return [
            (b, c)
            for c, b in itertools.product(self.context, self.batch)
            if (b, c) not in excluded
        ]

    @model_validator(mode="after")
    def _non_empty(self) -> GridSpec:
        if self.points is not None and (
            self.batch or self.context or self.exclude
        ):
            raise ValueError(
                "give either points, or batch and context (with exclude), not both"
            )
        pts = self.expanded()
        if not pts:
            raise ValueError(
                "the grid has no point: give batch and context, or points"
            )
        for b, c in pts:
            if b <= 0 or c <= 0:
                raise ValueError(
                    f"batch and context must be positive, got ({b}, {c})"
                )
        return self


class WindowSpec(_Strict):
    """Warm-up, profiled and timed windows: steps for AR, canvases for TD. None: the defaults."""

    warm: int | None = Field(default=None, ge=0)
    profiled: int | None = Field(default=None, gt=0)
    timed: int | None = Field(default=None, gt=0)


class PrecisionSpec(_Strict):
    """Weight and KV-cache formats."""

    weights: Literal["checkpoint", "fp8"] = Field(
        default="checkpoint",
        description=(
            "checkpoint: as stored (BF16, or the checkpoint's own quantization); "
            "fp8: vLLM's online per-tensor FP8 of a BF16 checkpoint"
        ),
    )
    kv_cache: Literal["auto", "fp8"] = Field(default="auto")


class EngineSpec(_Strict):
    """The serving engine and its settings."""

    name: Literal["vllm", "sglang"] = Field(
        default="vllm",
        description="vllm (0.28.0), or sglang (0.5.23; AR only, no plugins)",
    )
    version: str | None = Field(
        default=None,
        description="expected engine version (default: 0.28.0 for vllm, 0.5.23 for sglang)",
    )
    args: dict[str, Any] = Field(
        default_factory=dict, description="passed to the engine unchanged"
    )
    plugins: list[str] = Field(
        default_factory=list, description="roofscope.plugins to apply"
    )
    gpu_memory_utilization: float = Field(default=0.90, gt=0.0, le=1.0)
    max_num_batched_tokens: int = Field(default=16384, gt=0)
    attention_backend: str | None = Field(default=None)
    moe_backend: str | None = Field(default=None)
    async_scheduling: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_plugins(self) -> EngineSpec:
        if self.plugins:
            from roofscope import plugins as plugin_registry

            plugin_registry.validate(self.plugins)
        return self


class HardwareSpec(_Strict):
    """The GPU, and where the runs execute (this machine or Modal)."""

    gpu: Literal["h200", "h100", "b200", "a100"] = Field(default="h200")
    backend: Literal["local", "modal"] = Field(default="modal")


class MeasureSpec(_Strict):
    """What each run records."""

    eager_reference: bool = Field(
        default=True,
        description="run every point once in eager mode to label its kernels",
    )
    record_routing: bool = Field(default=True)
    record_tokens: bool = Field(default=True)
    prefill_headroom: int = Field(
        default=6144,
        ge=0,
        description="tokens a request may generate while the others prefill",
    )


class AnalysisSpec(_Strict):
    """Inputs of the accounting that are not measured in the run."""

    targets: dict[str, float] = Field(
        default_factory=dict, description="eta*_c per component (default 0.8)"
    )

    @model_validator(mode="after")
    def _positive_targets(self) -> AnalysisSpec:
        for comp, val in self.targets.items():
            if not (0.0 < val <= 1.0):
                raise ValueError(
                    f"target efficiency for {comp!r} must be in (0, 1], got {val}"
                )
        return self


#: Plugins that require Hopper SM90 kernels.
_SM90_ONLY_PLUGINS = frozenset({"window", "hd512", "attn512"})


class EvalConfig(_Strict):
    """One evaluation: one model, one decoder, a grid of points, one GPU."""

    name: str = Field(description="names the run directories and the report")
    model: ModelSpec
    decoder: DecoderSpec
    data: DataSpec = Field(default_factory=DataSpec)
    grid: GridSpec
    windows: WindowSpec = Field(default_factory=WindowSpec)
    precision: PrecisionSpec = Field(default_factory=PrecisionSpec)
    engine: EngineSpec = Field(default_factory=EngineSpec)
    hardware: HardwareSpec = Field(default_factory=HardwareSpec)
    measure: MeasureSpec = Field(default_factory=MeasureSpec)
    analysis: AnalysisSpec = Field(default_factory=AnalysisSpec)

    @model_validator(mode="after")
    def _supported(self) -> EvalConfig:
        if self.engine.name == "sglang" and (
            self.decoder.mode != "ar" or self.engine.plugins
        ):
            raise ValueError(
                "the SGLang engine runs AR decoding without plugins only"
            )
        if self.decoder.mode == "td" and self.hardware.gpu == "b200":
            # DiffusionGemma's per-sequence causal flag needs FlashAttention 4, which vLLM 0.28
            # disables on Blackwell for head sizes 256 and 512 (Gemma 4's) and replaces by FA2.
            raise ValueError(
                "TD (DiffusionGemma) does not run on the B200 with vLLM 0.28: it needs FlashAttention 4, "
                "which vLLM disables there for head sizes 256 and 512"
            )
        if self.hardware.gpu == "a100" and self.precision.weights == "fp8":
            raise ValueError(
                "online FP8 weights require Hopper/Blackwell; A100 has no FP8 tensor cores"
            )
        if self.hardware.gpu in ("a100", "b200"):
            bad = sorted(_SM90_ONLY_PLUGINS & set(self.engine.plugins))
            if bad:
                raise ValueError(
                    f"plugins {bad} require Hopper (SM90) and cannot run on {self.hardware.gpu}"
                )
        return self

    def runs(self) -> list[dict[str, Any]]:
        """The engine-level runs of this evaluation, as keyword arguments of
        `roofscope.engine.run_config.RunConfig` plus a `name` (the run directory).
        """
        common: dict[str, Any] = {
            "model": self.model.id,
            "revision": self.model.revision,
            "mode": self.decoder.mode,
            "points": self.grid.expanded(),
            "canvas": self.decoder.canvas,
            "denoise_steps": self.decoder.denoise_steps,
            "early_exit": self.decoder.early_exit,
            "gpu": self.hardware.gpu,
            "gpu_memory_utilization": self.engine.gpu_memory_utilization,
            "max_num_batched_tokens": self.engine.max_num_batched_tokens,
            "attention_backend": self.engine.attention_backend,
            "moe_backend": self.engine.moe_backend,
            "async_scheduling": self.engine.async_scheduling,
            "quantization": "fp8" if self.precision.weights == "fp8" else None,
            "kv_cache_dtype": "fp8"
            if self.precision.kv_cache == "fp8"
            else None,
            "fixes": list(self.engine.plugins),
            "extra_engine_args": dict(self.engine.args),
            "record_routing": self.measure.record_routing,
            "record_tokens": self.measure.record_tokens,
            "prefill_headroom": self.measure.prefill_headroom,
            "tokenizer": self.model.tokenizer or self.model.id,
            "prompt_mode": self.data.framing,
            "prompt_source": self.data.source,
        }
        common.update(_window_fields(self.decoder.mode, self.windows))
        out = [
            {
                "name": f"{self.name}_graph",
                **common,
                "eager": False,
                "repeat": r,
            }
            for r in range(self.grid.repeats)
        ]
        if self.measure.eager_reference:
            # one repeat, short windows: the eager run only provides labels
            eager = {**common, "eager": True, "repeat": 0}
            eager.update(
                _window_fields(
                    self.decoder.mode,
                    WindowSpec(warm=self.windows.warm, profiled=1, timed=1)
                    if self.decoder.mode == "td"
                    else WindowSpec(warm=200, profiled=16, timed=16),
                )
            )
            out.append({"name": f"{self.name}_eager", **eager})
        return out


def _window_fields(mode: str, w: WindowSpec) -> dict[str, int]:
    if mode == "td":
        keys = ("warm_canvases", "profiled_canvases", "timed_canvases")
    else:
        keys = ("ar_warm_steps", "ar_profiled_steps", "ar_timed_steps")
    return {
        k: v
        for k, v in zip(keys, (w.warm, w.profiled, w.timed), strict=True)
        if v is not None
    }


def load_config(path: str | Path) -> EvalConfig:
    """Read and validate an evaluation config (YAML or JSON)."""
    data = yaml.safe_load(Path(path).read_text())
    return EvalConfig.model_validate(data)


def reference_markdown() -> str:
    """The config reference in Markdown, generated from the models above."""
    lines = [
        "# Config reference",
        "",
        "Generated by `python -m roofscope.config`; every field of an evaluation config.",
        "",
    ]
    sections: list[tuple[str, Any]] = [("(top level)", EvalConfig)] + [
        (name, field.annotation)
        for name, field in EvalConfig.model_fields.items()
        if isinstance(field.annotation, type)
        and issubclass(field.annotation, BaseModel)
    ]
    for title, model in sections:
        assert isinstance(model, type) and issubclass(model, BaseModel)
        lines += [
            f"## {title}",
            "",
            (model.__doc__ or "").strip(),
            "",
            "| field | type | default | meaning |",
            "|---|---|---|---|",
        ]
        for name, field in model.model_fields.items():
            if (
                title == "(top level)"
                and isinstance(field.annotation, type)
                and issubclass(field.annotation, BaseModel)
            ):
                continue
            annotation = (
                field.annotation.__name__
                if isinstance(field.annotation, type)
                else str(field.annotation).replace("typing.", "")
            ).replace("|", "\\|")
            if field.is_required():
                default = "required"
            elif field.default_factory is not None:
                factory: Any = field.default_factory
                default = repr(factory())
            else:
                default = repr(field.default)
            lines.append(
                f"| `{name}` | `{annotation}` | `{default}` | {field.description or ''} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(reference_markdown())
