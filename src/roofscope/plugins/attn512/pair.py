"""Host launcher for the paired-CTA head-dimension-512 attention kernel (`fa_pair.py`).

The kernel splits the head dimension of 512 across a cluster of two CTAs: each holds 256 of the 512
columns of Q, K, V and O, computes partial scores over its half, exchanges them with its partner
through distributed shared memory, and runs FlashAttention 4's head-dimension-256 pipeline on its
half.

`attn512_pair` compiles one kernel per configuration (causal or not, paging, GQA ratio, tile and
stage counts, exchange mode) with CuTe DSL on first use, caches it, and launches it.
"""

from __future__ import annotations

from typing import Any

import torch

_compiled: dict[tuple[Any, ...], Any] = {}


def attn512_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    *,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    dynamic_causal: torch.Tensor | None = None,
    causal: bool = True,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    tile_n: int = 64,
    num_stages: int = 2,
    xmode: int = 2,
    xpipe: bool = False,
    xsched: bool = False,
) -> torch.Tensor:
    """Attention over (paged) K and V at head dimension 512, BF16; returns `out`.

    `xmode` selects the score exchange (the engine uses 9: FP16 fragments pushed with 16-byte
    asynchronous stores into one of two alternating buffers; see `make_pair.py`).
    """
    import cutlass
    import cutlass.cute as cute
    from vllm.vllm_flash_attn.cute.cute_dsl_utils import to_cute_tensor
    from vllm.vllm_flash_attn.cute.utils import AuxData

    from roofscope.plugins.attn512.fa_pair import FlashAttentionForwardSm90Pair

    if q.shape[-1] != 512 or k.shape[-1] != 512 or v.shape[-1] != 512:
        raise ValueError(
            f"attn512_pair requires head_dim=512, got {q.shape[-1]}, {k.shape[-1]}, {v.shape[-1]}"
        )
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"attn512_pair requires bfloat16 q/k/v, got {q.dtype}, {k.dtype}, {v.dtype}"
        )
    if xmode == 9 and tile_n % 16 != 0:
        raise ValueError(
            f"attn512_pair xmode=9 requires tile_n divisible by 16, got {tile_n}"
        )
    heads_q, heads_kv = q.shape[-2], k.shape[-2]
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    out_tensor = torch.empty_like(q) if out is None else out
    if out_tensor.dtype != torch.bfloat16:
        raise ValueError(
            f"attn512_pair requires bfloat16 out, got {out_tensor.dtype}"
        )
    page_size = k.shape[1] if page_table is not None else None
    key = (
        q.device.index,
        causal,
        cu_seqlens_k is None,
        seqused_k is None,
        page_table is not None,
        page_size,
        dynamic_causal is None,
        heads_q // heads_kv,
        tile_n,
        num_stages,
        xmode,
        xpipe,
        xsched,
    )
    if key not in _compiled:
        fa = FlashAttentionForwardSm90Pair(
            cutlass.BFloat16,
            256,
            256,
            heads_q // heads_kv,
            is_causal=causal,
            is_local=False,
            pack_gqa=True,
            tile_m=128,
            tile_n=tile_n,
            num_stages=num_stages,
            num_threads=384,
            Q_in_regs=False,
            intra_wg_overlap=True,
            mma_pv_is_rs=True,
            paged_kv_non_tma=page_size not in (None, tile_n),
            is_split_kv=False,
            xmode=xmode,
            xpipe=xpipe,
            xsched=xsched,
        )
        cq, ck, sk = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0)
            if t is not None
            else None
            for t in (cu_seqlens_q, cu_seqlens_k, seqused_k)
        ]
        dc = (
            to_cute_tensor(dynamic_causal, assumed_align=4, leading_dim=0)
            if dynamic_causal is not None
            else None
        )
        pt = (
            to_cute_tensor(page_table, assumed_align=4, leading_dim=1)
            if page_table is not None
            else None
        )
        qt, kt, vt, ot = [to_cute_tensor(t) for t in (q, k, v, out_tensor)]
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        _compiled[key] = cute.compile(
            fa,
            qt,
            kt,
            vt,
            ot,
            None,
            softmax_scale,
            cq,
            ck,
            None,
            sk,
            dc,
            pt,
            None,
            None,
            None,
            None,
            AuxData(None, None),
            None,
            stream,
            options="--enable-tvm-ffi",
        )
    _compiled[key](
        q.detach(),
        k.detach(),
        v.detach(),
        out_tensor.detach(),
        None,
        softmax_scale,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        seqused_k,
        dynamic_causal,
        page_table,
        None,
        None,
        None,
        None,
        AuxData(None, None),
        None,
    )
    return out_tensor
