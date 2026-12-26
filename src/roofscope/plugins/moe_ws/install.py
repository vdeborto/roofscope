"""Replace vLLM's Triton FP8 expert computation by the two-kernel version in roofscope.plugins.moe_ws.kernel.

Installed by `roofscope.plugins.apply` after `import vllm` and before the engine is built (it
patches classes).

What it changes. vLLM's TritonExperts.apply (the FP8 W8A8 expert path that online FP8 uses for
DiffusionGemma's 128 experts) is replaced, for FP8 inputs without expert parallelism or LoRA, by
`kernel.moe`: GEMM1 with the activation and an FP8 quantisation of h fused in, a row-wise
quantisation of h, and GEMM2 with the routing weight and the sum over the k experts of a token
fused in (atomic adds into the output). On its first call for a layer, the expert weights are
rewritten once, in place, to the layout the kernels read: gate and up rows padded from 704 to 768
and interleaved in blocks of 128, and the down weight padded to 768 columns with zeros (exact:
padded columns produce h = act(0) * 0 = 0). Expert weight memory grows by 768/704 - 1 = 9%.

Numerics: the input x arrives quantised by vLLM (per tensor); h is quantised per row (vLLM: per
tensor), so the result is at least as accurate as the original path. Before the first use the
patch checks itself against an FP32 reference on the layer's own weights and logs the error.

Scope: TD only, and only DiffusionGemma's expert shapes (E = 128, d = 2816, f_E = 704; the first
call on other shapes raises). For an AR run the plugin installs nothing and says so, because vLLM's
kernel is faster on AR's small decode batches;
ROOFSCOPE_MOE_WS_FORCE=1 installs it anyway. By default it also sets
TritonExperts.expects_unquantized_inputs, so that vLLM does not quantise x per tensor and the
kernel quantises it per token in one pass (ROOFSCOPE_MOE_WS_DEFER_XQUANT=0 turns this off).

The plan (tile sizes) is chosen from the number of (token, expert) assignments A = N k:
A <= 512 -> 16-row tiles, A <= 4096 -> 64-row tiles, else 128-row tiles. With
ROOFSCOPE_MOE_WS_MIN_TOKENS=n (default 0) calls with fewer than n tokens raise, so that a model
whose small decode batches are faster in vLLM's kernel (AR) is not patched by mistake.

Book: Decoding at the Ridge, Kernel design, MoE kernel:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/kernel-design/#kern-experts
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from roofscope.plugins.moe_ws.kernel import Plan

log = logging.getLogger("roofscope.moe_ws")

G, FEP = 128, 768
STATE = {
    "calls": 0,
    "layers": 0,
    "checked": False,
    "check_err": None,
    "acts": set(),
    "cls": set(),
    "in_dtype": set(),
}


def _plans() -> list[tuple[int, Plan]]:
    """(largest A = N k it serves, plan), by increasing A."""
    from roofscope.plugins.moe_ws.kernel import Plan

    base = Plan(
        scale_mode=3, g=G, fep=FEP, bn1=2 * G, bk2=G, mask_pad=True, fe_real=704
    )
    return [
        (512, replace(base, bm1=16, bm2=16, w1=4, w2=4, st1=4, st2=4)),
        (4096, replace(base, bm1=64, bm2=64, w1=4, w2=4, st1=4, st2=4)),
        (1 << 62, replace(base, bm1=128, bm2=128, w1=8, w2=8, st1=3, st2=3)),
    ]


def _plan_for(A: int) -> Plan:
    if _PLANS is None:
        raise RuntimeError("moe_ws: install() must run before _plan_for()")
    return next((p for limit, p in _PLANS if A <= limit), _PLANS[-1][1])


_PLANS: list[tuple[int, Plan]] | None = None


def _align(ids, bm, E):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    r = moe_align_block_size(ids, bm, E)
    return r[0], r[1], r[2]


def _transform(w1: torch.Tensor, w2: torch.Tensor) -> None:
    from roofscope.plugins.moe_ws.kernel import interleave_w13, pad_w2

    E, two_fe, d = w1.shape
    fe = two_fe // 2
    if (E, d, fe) != (128, 2816, 704):
        raise ValueError(
            f"moe_ws: unexpected expert shapes {tuple(w1.shape)} and {tuple(w2.shape)}"
        )
    w1.data = interleave_w13(w1.data, fe=fe, g=G, fep=FEP)
    w2.data = pad_w2(w2.data, FEP)
    setattr(w1, "_rs_ws", (fe, FEP, G))  # noqa: B010
    setattr(w2, "_rs_ws", (fe, FEP, G))  # noqa: B010
    STATE["layers"] += 1


def _reference(xq, xs, ids, tw, w1, w2, s1, s2, act):
    """FP32 math on the layer's (padded, interleaved) weights for the first 32 tokens."""
    n = min(32, xq.shape[0])
    gate_rows = torch.arange(FEP, device=w1.device)
    blk, off = gate_rows // G, gate_rows % G
    gidx, uidx = blk * 2 * G + off, blk * 2 * G + G + off
    x = xq[:n].float() * xs[:n, None]
    out = torch.zeros(n, w2.shape[1], device=xq.device)
    for t in range(n):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            W = w1[e].float() * s1[e]
            g, u = W[gidx] @ x[t], W[uidx] @ x[t]
            if act == 0:
                a = torch.nn.functional.gelu(g, approximate="tanh")
            elif act == 1:
                a = torch.nn.functional.silu(g)
            else:
                a = torch.nn.functional.gelu(g)
            out[t] += tw[t, j].float() * ((w2[e].float() * s2[e]) @ (a * u))
    return out


def install(mode: str) -> str:
    """Patch vLLM's Triton FP8 experts for a run of the given decoder ('ar' or 'td')."""
    global _PLANS
    if mode != "td" and os.environ.get("ROOFSCOPE_MOE_WS_FORCE") != "1":
        return "moe_ws: not installed for an AR run (vLLM's kernel is faster on decode batches)"
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import triton_moe as tm

    from roofscope.plugins.moe_ws import kernel as K

    _PLANS = _plans()
    if getattr(tm.TritonExperts.apply, "_rs_ws", False):
        return "moe_ws: already installed"
    orig = tm.TritonExperts.apply
    acts = {
        MoEActivation.GELU_TANH: 0,
        MoEActivation.SILU: 1,
        MoEActivation.GELU: 2,
    }
    min_tokens = int(os.environ.get("ROOFSCOPE_MOE_WS_MIN_TOKENS", "0"))

    def _quant_per_tensor_fp8(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fmax = torch.finfo(torch.float8_e4m3fn).max
        scale = x.abs().amax().float().clamp_min(1e-12) / fmax
        xq = (x.float() / scale).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
        return xq, scale.reshape(1)

    def _expert_scale(scale: torch.Tensor, num_experts: int) -> torch.Tensor:
        flat = scale.reshape(-1).float()
        if flat.numel() == 1:
            return flat.expand(num_experts).contiguous()
        return flat.reshape(num_experts)

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        qc = self.quant_config
        usable = (
            qc.use_fp8_w8a8
            and self.block_shape is None
            and expert_map is None
            and not apply_router_weight_on_input
            and getattr(self, "_lora_context", None) is None
            and hidden_states.dtype in (torch.float8_e4m3fn, torch.bfloat16)
            and activation in acts
            and hidden_states.shape[0] >= min_tokens
        )
        if getattr(w1, "_rs_ws", None) is None:
            if not usable:
                if (
                    qc.use_fp8_w8a8
                    and hidden_states.dtype != torch.float8_e4m3fn
                    and a1q_scale is None
                ):
                    hidden_states, a1q_scale = _quant_per_tensor_fp8(
                        hidden_states
                    )
                return orig(
                    self,
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    workspace13,
                    workspace2,
                    expert_tokens_meta,
                    apply_router_weight_on_input,
                )
            _transform(w1, w2)
        elif not usable:
            raise RuntimeError(
                "moe_ws: weights are in the roofscope layout but this call cannot use it "
                f"(dtype {hidden_states.dtype}, activation {activation}, N {hidden_states.shape[0]})"
            )
        N = hidden_states.shape[0]
        E = w1.shape[0]
        a = acts[activation]
        STATE["acts"].add(str(activation))
        STATE["cls"].add(type(self).__name__)
        if hidden_states.dtype == torch.float8_e4m3fn:
            if a1q_scale is None:
                raise RuntimeError(
                    "moe_ws: FP8 hidden_states arrived without a1q_scale"
                )
            xq = hidden_states
            xs = a1q_scale.reshape(-1).float()
            if xs.numel() == 1:
                xs = xs.expand(N).contiguous()
        else:
            # input quantisation deferred to here (see install): one pass, one scale per token
            xq, xs = K.quant_rows(hidden_states)
        STATE["in_dtype"].add(str(hidden_states.dtype))
        s1 = _expert_scale(self.w1_scale, E)
        s2 = _expert_scale(self.w2_scale, E)
        plan = _plan_for(N * topk_ids.shape[1])
        dst = (
            output
            if output.is_contiguous()
            else torch.empty(
                output.shape, device=output.device, dtype=output.dtype
            )
        )
        K.moe(
            xq,
            topk_weights,
            topk_ids,
            w1,
            w2,
            s1,
            s2,
            plan,
            _align,
            a,
            xq=(xq, xs),
            out=dst,
        )
        if dst is not output:
            output.copy_(dst)
        STATE["calls"] += 1
        if (
            not STATE["checked"]
            and not torch.cuda.is_current_stream_capturing()
        ):
            STATE["checked"] = True
            ref = _reference(xq, xs, topk_ids, topk_weights, w1, w2, s1, s2, a)
            n = ref.shape[0]
            err = float(
                (output[:n].float() - ref).norm() / ref.norm().clamp_min(1e-30)
            )
            STATE["check_err"] = err
            log.info(
                "moe_ws self-check on %d tokens: relative error %.4f (activation %s, class %s)",
                n,
                err,
                activation,
                type(self).__name__,
            )
        return None

    setattr(apply, "_rs_ws", True)  # noqa: B010
    tm.TritonExperts.apply = apply
    defer = os.environ.get("ROOFSCOPE_MOE_WS_DEFER_XQUANT", "1") == "1"
    if defer:
        # ask vLLM's prepare step not to quantise x per tensor (two passes over x) when this
        # instance is eligible for the fused row-wise quantisation path
        def _expects_unquantized(self) -> bool:
            qc = getattr(self, "quant_config", None)
            return bool(
                qc is not None
                and qc.use_fp8_w8a8
                and self.block_shape is None
                and getattr(self, "_lora_context", None) is None
                and min_tokens == 0
            )

        tm.TritonExperts.expects_unquantized_inputs = property(
            _expects_unquantized
        )
    return (
        f"moe_ws: TritonExperts.apply patched (plans by assignments <=512/<=4096/else, min tokens {min_tokens}, "
        f"x quantised {'per token in the kernel' if defer else 'per tensor by vLLM'})"
    )
