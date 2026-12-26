"""From an evaluation config to the inputs of the cost model and the accounting.

Every command that computes a roofline for a config (`predict`, `report`, `ncu-check` and the
memory plan) takes these three things from here, so that they agree:

- **formats**: whether the linear-layer GEMMs run in FP8 (vLLM's online FP8, or an FP8
  checkpoint) and whether the KV cache is FP8; they set the byte widths and the compute ceilings;
- **work**: TD's canvas b and denoising passes S (the per-step cost averages S + 1 passes);
- **opts**: the byte widths of `costmodel.Opts`.

TD with early exit (the model's own, variable number of passes per canvas) has no cost model yet;
`work` refuses it rather than account it as S fixed passes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from roofscope.config import EvalConfig
from roofscope.core import costmodel as cm
from roofscope.core import report
from roofscope.core.decoders import CostModel, Decoder
from roofscope.core.hardware import Ceilings
from roofscope.core.structure import Structure


@dataclass(frozen=True)
class Formats:
    """Numeric precision flags for weights and KV cache."""

    fp8_weights: (
        bool  # linear-layer GEMMs on FP8 tensor cores, weights at one byte
    )
    kv_fp8: bool  # one byte per cached element


def formats(cfg: EvalConfig, model: CostModel) -> Formats:
    """Resolve FP8 weight and KV-cache flags for a config and model."""
    fp8 = cfg.precision.weights == "fp8" or (
        isinstance(model, Structure) and model.fp8_checkpoint
    )
    return Formats(fp8_weights=fp8, kv_fp8=cfg.precision.kv_cache == "fp8")


def work(cfg: EvalConfig) -> cm.Work:
    """The decoding setup of the cost model (B is set per point)."""
    if cfg.decoder.mode == "td" and cfg.decoder.early_exit:
        raise NotImplementedError(
            "TD with early exit has no cost model yet: the passes per canvas vary"
        )
    return cm.Work(b=cfg.decoder.canvas, S=cfg.decoder.denoise_steps)


def opts(cfg: EvalConfig, model: CostModel) -> cm.Opts:
    """Byte widths: one byte per FP8 weight and per FP8 cache element, else two. Weight groups with
    stored bytes (inspected, or from a quantized checkpoint's config) keep those.
    """
    f = formats(cfg, model)
    return cm.Opts(
        bw=1.0 if f.fp8_weights else 2.0, bkv=1.0 if f.kv_fp8 else 2.0
    )


def build_report(
    cfg: EvalConfig,
    records: Sequence[Mapping[str, Any]],
    model: CostModel,
    decoder: Decoder,
    ceilings: Ceilings,
) -> dict[str, Any]:
    """The accounting report of the evaluation's graph runs (`<name>_graph`)."""
    f = formats(cfg, model)
    return report.build(
        records,
        run_name=f"{cfg.name}_graph",
        model=model,
        decoder=decoder,
        ceilings=ceilings,
        fp8_weights=f.fp8_weights,
        kv_fp8=f.kv_fp8,
        work=work(cfg),
        targets=cfg.analysis.targets,
        meta={"config": cfg.model_dump()},
    )
