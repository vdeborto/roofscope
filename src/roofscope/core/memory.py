"""Does a point fit on the GPU? Weights and cache of B sequences at context C.

A measured point is only meaningful when all B sequences decode together. When their caches do
not fit next to the weights, vLLM runs as many sequences as fit and queues the rest; the bench
records such a point as `partial` and the analysis leaves it out. This module predicts that before
any GPU time is spent:

    weights  = stored bytes of every weight group (measured when `roofscope.engine.vllm.inspect` gave them,
               else parameters x byte width of `Opts`)
    cache    = B x sum over layers of (cached tokens x elements per token x bytes per element)
               + B x sum over linear mixers of (state elements x bytes per state element)

where a global layer caches C + n tokens and a sliding-window layer of window W at most W of them
(`Mixer.window` stores the reach W - 1), with n the tokens a sequence generates up to the end of
the measurement (`roofscope.planning.generated_tokens`). The check `weights + cache <= u M` (M the
GPU memory, u vLLM's `gpu_memory_utilization`) is necessary, not sufficient: activations, CUDA
graphs and allocator fragmentation take a few more GB, which the engine measures at start-up, and
vLLM 0.28's hybrid KV-cache allocator spends more per token than the cache needs for models with
window and global layers (Gemma 4: about 533 KB per token allocated, against 225 KB of cache with
every layer uncapped). The plan can therefore pass a point that then decodes only part of its
batch; the bench records vLLM's KV capacity (`kv_cache_tokens`) and the report says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from roofscope.core.costmodel import Opts
from roofscope.core.structure import Structure


@dataclass(frozen=True)
class MemoryPlan:
    """Estimated GPU memory footprint for a batch at a given context."""

    weights_bytes: float
    cache_bytes: float  # KV cache and linear-mixer state of all B sequences
    available_bytes: float  # u M

    @property
    def needed_bytes(self) -> float:
        """Total memory required for weights and caches, in bytes."""
        return self.weights_bytes + self.cache_bytes

    @property
    def fits(self) -> bool:
        """Whether required bytes fit within the available memory budget."""
        return self.needed_bytes <= self.available_bytes


def weight_bytes(s: Structure, o: Opts) -> float:
    """Stored bytes of all weights: linear layers at `o.bw` bytes per parameter, the rest
    (embeddings, norms, router) at `o.bwOther`, unless the structure carries measured bytes.
    """
    total = s.embedding.nbytes(o.bwOther) + s.final_norm.nbytes(o.bwOther)
    if not s.tied:
        total += s.head.nbytes(o.bwOther)
    if s.self_conditioning_width > 0:
        total += (
            3.0 * s.hidden_size * s.self_conditioning_width + s.hidden_size
        ) * o.bwOther
    for layer in s.layers:
        ffn = layer.ffn
        total += layer.mixer.projections.nbytes(o.bw) + layer.other.nbytes(
            o.bwOther
        )
        total += sum(
            w.nbytes(o.bw) for w in (ffn.dense, ffn.shared) if w is not None
        )
        total += ffn.router.nbytes(o.bwOther) if ffn.router is not None else 0.0
        if ffn.routed_per_expert is not None:
            total += ffn.num_experts * ffn.routed_per_expert.nbytes(o.bw)
    return total


def cache_bytes(
    s: Structure, batch: int, context: int, new_tokens: int, o: Opts
) -> float:
    """Cache of `batch` sequences holding `context + new_tokens` positions each (window layers: at
    most their window, `reach + 1` positions, when `o.honourWindow` is True).
    """
    tokens = context + new_tokens
    per_sequence = 0.0
    for layer in s.layers:
        m = layer.mixer
        if m.kind == "linear":
            per_sequence += m.state_elements * m.state_bytes_per_element
            continue
        cached = (
            min(tokens, m.window + 1)
            if (o.honourWindow and math.isfinite(m.window))
            else tokens
        )
        per_sequence += cached * m.cache_elements_per_token(o.kvOnce) * o.bkv
    return batch * per_sequence


def plan(
    s: Structure,
    batch: int,
    context: int,
    new_tokens: int,
    o: Opts,
    memory_bytes: float,
    utilization: float,
) -> MemoryPlan:
    """Estimate GPU memory usage and fit for a batch and context."""
    return MemoryPlan(
        weight_bytes(s, o),
        cache_bytes(s, batch, context, new_tokens, o),
        utilization * memory_bytes,
    )
