"""Expert routing recorded inside the production run.

The number of experts a pass touches, U, varies between runs, so it must be read from the timed run
itself, not from the eager run or from Nsight Compute. This recorder writes a histogram of
the router's choices, per step, layer and expert, from inside the forward pass, so that it is
captured into full CUDA graphs and replayed with them:

  * vLLM's router calls `capture_fn(topk_ids)` for every MoE layer (the routed-experts hook);
  * each call launches one small Triton kernel that reads a device-side step index and
    atomically adds 1 to counts[step, layer, expert] for every (token, choice);
  * after the last MoE layer of the step a one-thread kernel increments the step index;
  * "monolithic" backends route inside their own kernel and never call `capture_fn` (vLLM's
    Triton-kernels backend for MXFP4 experts, gpt-oss); for those the recorder wraps the MoE
    runner's `_apply_quant_method`, which receives the router logits inside vLLM's MoE custom op,
    and takes their top-k with one more small kernel (`_rs_routing_topk`).

Both paths run inside the custom op that wraps every MoE layer: torch.compile does not trace into
it, so the recorder's calls happen in Python at every eager step and at graph capture, and the
graph replays their kernels. (A forward hook on the router module would not work: the router runs
in the compiled region, which is traced once, before the recorder is bound.)

No host work runs between steps, so the recorder does not disturb asynchronous scheduling. Its
kernels are named `_rs_routing_*`, so the analysis can subtract their time.

Book: Decoding at the Ridge, Measured inputs, Measured expert routing:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/measured-inputs/#eff-routing
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import triton
import triton.language as tl

MAX_STEPS = 512


@triton.jit
def _rs_routing_hist(
    ids_ptr,
    n,
    counts_ptr,
    step_ptr,
    layer_off,
    step_stride,
    max_steps,
    E,
    BLOCK: tl.constexpr,
):
    """Add 1 to counts[step, layer, e] for each of the n expert ids e of one layer's tokens.
    `counts` is [max_steps, L, E] int32; `layer_off` = layer E and `step_stride` = L E are the
    flat offsets of the layer and of one step; the step index is read on the device, so the
    kernel can be replayed from a CUDA graph.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    msk = offs < n
    e = tl.load(ids_ptr + offs, mask=msk, other=0).to(tl.int64)
    ok = (
        msk & (e >= 0) & (e < E)
    )  # the router may leave unset ids in dummy warm-up batches
    st = tl.maximum(tl.minimum(tl.load(step_ptr), max_steps - 1), 0).to(
        tl.int64
    )
    tl.atomic_add(
        counts_ptr + st * step_stride + layer_off + tl.where(ok, e, 0),
        1,
        mask=ok,
    )


@triton.jit
def _rs_routing_topk(
    logits_ptr, stride, ids_ptr, E, K: tl.constexpr, BLOCK_E: tl.constexpr
):
    """Top-k expert ids of one token's router logits, by k rounds of argmax (E is at most a few
    hundred). Used when the MoE backend routes inside its own kernel (`bind`).
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    x = tl.load(
        logits_ptr + row * stride + offs, mask=offs < E, other=float("-inf")
    ).to(tl.float32)
    for j in tl.static_range(K):
        best = tl.argmax(x, axis=0)
        tl.store(ids_ptr + row * K + j, best)
        x = tl.where(offs == best, float("-inf"), x)


@triton.jit
def _rs_routing_step(step_ptr):
    tl.store(step_ptr, tl.load(step_ptr) + 1)


class RoutingHistogram:
    """Device-side per-(step, layer, expert) assignment histogram."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        device: str = "cuda",
        layer_ids: list[int] | None = None,
    ) -> None:
        self.L, self.E = num_layers, num_experts
        self.counts = torch.zeros(
            MAX_STEPS, num_layers, num_experts, dtype=torch.int32, device=device
        )
        self.step = torch.zeros(1, dtype=torch.int32, device=device)
        self.last_layer = -1
        self.layer_ids: list[int] = (
            list(layer_ids)
            if layer_ids is not None
            else list(range(num_layers))
        )

    def capture(self, layer_slot: int, topk_ids: torch.Tensor) -> None:
        """Accumulate routed expert counts for one layer in the current step."""
        ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
        n = ids.numel()
        if n > 0:
            _rs_routing_hist[(triton.cdiv(n, 1024),)](  # type: ignore[index]
                ids,
                n,
                self.counts,
                self.step,
                layer_slot * self.E,
                self.L * self.E,
                MAX_STEPS,
                self.E,
                BLOCK=1024,
            )
        if layer_slot == self.last_layer:
            _rs_routing_step[(1,)](self.step)  # type: ignore[index]

    def reset(self) -> None:
        """Zero the recorded histograms and step counter."""
        self.counts.zero_()
        self.step.zero_()

    def read(self) -> tuple[torch.Tensor, int]:
        """Histograms of the steps since the last reset, on the CPU: [steps, L, E] int32."""
        torch.cuda.synchronize()
        n = int(self.step.item())
        if n > MAX_STEPS:
            raise RuntimeError(
                f"routing counter: {n} steps since the reset, more than MAX_STEPS = {MAX_STEPS}"
            )
        return self.counts[:n].cpu(), n


RECORDER: RoutingHistogram | None = None
_BIND_ENABLED: bool = False


def _moe_runner_class() -> type:
    try:
        from vllm.model_executor.layers.fused_moe.layer import MoERunner
    except ImportError:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
            MoERunner,
        )
    return MoERunner


def has_moe_layers(model: torch.nn.Module) -> bool:
    """Return whether model contains any vLLM MoERunner modules."""
    return any(isinstance(m, _moe_runner_class()) for m in model.modules())


def _num_experts(runner: torch.nn.Module) -> int:
    cfg = getattr(runner, "moe_config", None)
    routed = getattr(runner, "routed_experts", None)
    for v in (
        getattr(runner, "global_num_experts", None),
        getattr(routed, "global_num_experts", None),
        getattr(runner, "num_experts", None),
        getattr(cfg, "num_experts", None),
        getattr(cfg, "num_logical_experts", None),
    ):
        if isinstance(v, int) and v > 0:
            return v
    raise RuntimeError(
        f"routing: cannot read the number of experts of {type(runner).__name__}"
    )


def _top_k(runner: torch.nn.Module) -> int:
    routed = getattr(runner, "routed_experts", None)
    for v in (
        getattr(runner, "top_k", None),
        getattr(routed, "top_k", None),
        getattr(getattr(runner, "moe_config", None), "experts_per_token", None),
    ):
        if isinstance(v, int) and v > 0:
            return v
    raise RuntimeError(
        f"routing: cannot read the experts per token of {type(runner).__name__}"
    )


def top_k_ids(logits: torch.Tensor, k: int) -> torch.Tensor:
    """[tokens, k] int32 top-k expert ids, by `_rs_routing_topk` (excluded from every component)."""
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    tokens, E = logits.shape
    ids = torch.empty(tokens, k, dtype=torch.int32, device=logits.device)
    if tokens:
        _rs_routing_topk[(tokens,)](  # type: ignore[index]
            logits,
            logits.stride(0),
            ids,
            E,
            K=k,
            BLOCK_E=triton.next_power_of_2(E),
        )
    return ids


def bind(model: torch.nn.Module) -> str:
    """Attach the recorder to every MoE layer of `model`; call before CUDA graphs are captured.

    Compacts MoE layers into slots `0 .. len(runners) - 1` so dense layers in
    hybrid MoE models never leave all-zero rows in `counts`.
    """
    global RECORDER
    runners = [m for m in model.modules() if isinstance(m, _moe_runner_class())]
    if not runners:
        RECORDER = None
        return "routing: no MoE runner found"
    expert_counts = {_num_experts(r) for r in runners}
    if len(expert_counts) != 1:
        raise RuntimeError(
            f"routing: inconsistent expert counts across layers: {sorted(expert_counts)}"
        )
    E = next(iter(expert_counts))
    raw_ids = [int(r.layer_id) for r in runners]
    if len(set(raw_ids)) != len(raw_ids):
        raise RuntimeError(f"routing: duplicate MoE layer_ids: {raw_ids}")
    ids = sorted(raw_ids)
    slot_of = {lid: slot for slot, lid in enumerate(ids)}
    RECORDER = recorder = RoutingHistogram(len(ids), E, layer_ids=ids)
    recorder.last_layer = len(ids) - 1
    monolithic = 0
    for r in runners:
        slot = slot_of[int(r.layer_id)]
        if not r.routed_experts.quant_method.is_monolithic:
            r.router.set_capture_fn(
                lambda topk_ids, s=slot: recorder.capture(s, topk_ids)
            )
            continue
        monolithic += 1
        # vLLM may initialise the KV cache, hence bind, more than once: always wrap the original.
        original = getattr(r, "_rs_original_apply", r._apply_quant_method)
        r._rs_original_apply = original
        r._apply_quant_method = _counting(original, recorder, slot, _top_k(r))
    how = (
        "the runners' router logits (monolithic backend)"
        if monolithic == len(runners)
        else "the routers' capture hooks"
        if monolithic == 0
        else f"both paths ({monolithic} monolithic layers)"
    )
    return (
        f"routing: bound {len(runners)} MoE layers (ids {ids[0]}..{ids[-1]}), "
        f"{E} experts, through {how}"
    )


def _counting(
    apply: Any, recorder: RoutingHistogram, layer_id: int, k: int
) -> Any:
    """`MoERunner._apply_quant_method` that first counts the top-k experts of its router logits."""

    def wrapped(
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        recorder.capture(layer_id, top_k_ids(router_logits, k))
        return apply(hidden_states, router_logits, *args, **kwargs)

    return wrapped


def set_enabled(enabled: bool) -> None:
    """Enable or disable automatic binding during `initialize_kv_cache`."""
    global _BIND_ENABLED
    _BIND_ENABLED = enabled


def install() -> str:
    """Bind the recorder right after the KV cache is initialised, before graphs are captured."""
    global _BIND_ENABLED
    _BIND_ENABLED = True
    msgs = []
    import importlib

    for mod_name in (
        "vllm.v1.worker.gpu_model_runner",
        "vllm.v1.worker.gpu.model_runner",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except Exception as e:
            msgs.append(f"{mod_name}: {e}")
            continue
        cls = getattr(mod, "GPUModelRunner", None)
        if cls is None or getattr(cls, "_rs_routing_patched", False):
            continue
        orig_init_kv = cls.initialize_kv_cache

        def initialize_kv_cache(self, *a, _orig=orig_init_kv, **k):
            r = _orig(self, *a, **k)
            if _BIND_ENABLED:
                logging.getLogger("roofscope.routing").info(bind(self.model))
            return r

        cls.initialize_kv_cache = initialize_kv_cache
        cls._rs_routing_patched = True
        msgs.append(f"patched {mod_name}.GPUModelRunner.initialize_kv_cache")
    return "routing: " + "; ".join(msgs)
