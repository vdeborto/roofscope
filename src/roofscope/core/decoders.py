"""Decoders: which forward passes make up one engine step, and how many tokens they produce.

An engine step runs one forward pass. What that pass is depends on the decoder:

- **AR** (autoregressive): every step decodes one token for each of the B sequences; the pass
  reads the KV cache of context C and writes one new entry per sequence.
- **TD** (block text diffusion, DiffusionGemma): a canvas of b positions per sequence is refined by
  S denoising passes (bidirectional attention over the canvas; all but the first use the
  self-conditioning soft embedding) and then written to the KV cache by one commit pass. One
  canvas therefore takes S + 1 steps and produces b tokens per sequence.

A `Decoder` lists the passes of one **cycle** (one step for AR, one canvas for TD) with their
multiplicities; the per-step cost is the cycle's cost divided by its number of steps. A
speculative decoder (draft and verify passes, a measured number of accepted tokens) fits the same
interface.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from roofscope.core import costmodel as cm
from roofscope.core import structure as st

#: A model for the cost model: the book's calculator description or a layer-by-layer structure.
CostModel = cm.Model | st.Structure


class Decoder(Protocol):
    """The passes of one decoding cycle, for the cost model."""

    @property
    def name(self) -> str:
        """'ar', 'td', ..."""
        ...

    def cycle(
        self, work: cm.Work, context: float, distinct_experts: float | None
    ) -> list[tuple[float, cm.PassSpec]]:
        """(multiplicity, pass) for every pass of one cycle at the given context."""
        ...

    def steps_per_cycle(self, work: cm.Work) -> int:
        """Engine steps (forward passes) in one cycle."""
        ...

    def tokens_per_cycle(self, work: cm.Work) -> int:
        """Tokens one cycle adds to the B sequences together."""
        ...


@dataclass(frozen=True)
class Autoregressive:
    """Standard autoregressive decoding: one token per sequence per step."""

    name: str = "ar"

    def cycle(
        self, work: cm.Work, context: float, distinct_experts: float | None
    ) -> list[tuple[float, cm.PassSpec]]:
        """Return the single decode pass for one autoregressive step."""
        return [(1.0, cm.ar_decode(work, context, distinct_experts))]

    def steps_per_cycle(self, work: cm.Work) -> int:
        """Return the number of forward passes in one cycle (always 1)."""
        return 1

    def tokens_per_cycle(self, work: cm.Work) -> int:
        """Return the total tokens produced across the batch in one step."""
        return work.B


@dataclass(frozen=True)
class BlockDiffusion:
    """DiffusionGemma's fixed schedule: S denoising passes and one commit pass per canvas."""

    name: str = "td"

    def cycle(
        self, work: cm.Work, context: float, distinct_experts: float | None
    ) -> list[tuple[float, cm.PassSpec]]:
        """Return the S denoising passes and one commit pass for one canvas."""
        if work.S < 1:
            raise ValueError(f"denoise_steps S must be >= 1, got {work.S}")
        return [
            (1.0, cm.td_denoise(work, context, 0, distinct_experts)),
            (work.S - 1.0, cm.td_denoise(work, context, 1, distinct_experts)),
            (1.0, cm.td_commit(work, context, distinct_experts)),
        ]

    def steps_per_cycle(self, work: cm.Work) -> int:
        """Return the number of forward passes in one canvas cycle (S + 1)."""
        if work.S < 1:
            raise ValueError(f"denoise_steps S must be >= 1, got {work.S}")
        return work.S + 1

    def tokens_per_cycle(self, work: cm.Work) -> int:
        """Return the total tokens produced across the batch in one canvas."""
        return work.B * work.b


DECODERS: dict[str, Decoder] = {"ar": Autoregressive(), "td": BlockDiffusion()}


def tokens_per_step(decoder: Decoder, work: cm.Work) -> float:
    """Return the average tokens produced per engine step across a cycle."""
    return decoder.tokens_per_cycle(work) / decoder.steps_per_cycle(work)


@dataclass(frozen=True)
class StepCost:
    """FLOPs and bytes per engine step, per cost class, averaged over a cycle."""

    flops: dict[str, float]  # cost class -> FLOPs per step
    bytes: dict[str, float]  # cost class -> HBM bytes per step
    distinct_experts: float  # U used for the expert bytes
    tokens_per_step: float


def _default_classes(model: CostModel) -> tuple[str, ...]:
    if isinstance(model, st.Structure):
        return st.STRUCTURE_CLASSES
    return cm.CLASSES


def step_cost(
    model: CostModel,
    decoder: Decoder,
    batch: int,
    context: float,
    *,
    distinct_experts: float | None,
    fp8_weights: bool,
    kv_fp8: bool = False,
    classes: tuple[str, ...] | None = None,
    work: cm.Work | None = None,
) -> StepCost:
    """Cost of one step at batch B and context C.

    Args:
        model: Model description (book calculator or layer-by-layer Structure).
        decoder: Decoder schedule (AR or TD).
        batch: Batch size B.
        context: Cached context length C.
        distinct_experts: Measured distinct experts U per MoE layer, or None
            for independent uniform routing.
        fp8_weights: Whether linear weights are 1-byte FP8 (else 2-byte BF16).
        kv_fp8: Whether KV cache elements are 1-byte FP8 (else 2-byte BF16).
        classes: Cost classes to include (defaults to all classes of `model`).
        work: Optional Work parameters (canvas b, denoise steps S).

    Returns:
        Cycle-averaged FLOPs and HBM bytes per step and cost class.
    """
    selected = _default_classes(model) if classes is None else classes
    w = replace(work or cm.Work(), B=batch)
    opts = cm.Opts(bw=1.0 if fp8_weights else 2.0, bkv=1.0 if kv_fp8 else 2.0)
    flops = dict.fromkeys(selected, 0.0)
    nbytes = dict.fromkeys(selected, 0.0)
    used_u = 0.0
    for multiplicity, spec in decoder.cycle(w, context, distinct_experts):
        pc = (
            st.pass_cost(model, spec, opts)
            if isinstance(model, st.Structure)
            else cm.pass_cost(model, spec, opts)
        )
        used_u = pc.U
        for c in selected:
            flops[c] += multiplicity * pc.cls.get(c, {}).get("F", 0.0)
            nbytes[c] += multiplicity * pc.cls.get(c, {}).get("Q", 0.0)
    steps = decoder.steps_per_cycle(w)
    for c in selected:
        flops[c] /= steps
        nbytes[c] /= steps
    return StepCost(flops, nbytes, used_u, decoder.tokens_per_cycle(w) / steps)
