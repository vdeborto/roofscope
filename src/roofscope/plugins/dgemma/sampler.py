"""One-sweep softcap and sampling step for DiffusionGemma.

vLLM 0.28 applies the final-logit softcap in fp32 in `compute_logits`, then `_compiled_sample_step`
sweeps the [N, V] logits seven times (scale, Gumbel noise, two argmaxes, log-softmax, exp,
entropy). This module replaces both with one Triton kernel per canvas position that

  1. reads the raw bf16 logits once and computes, per block of the vocabulary, the block maximum
     m_b, the block sum Z_b = sum exp(s - m_b) and E_b = sum exp(s - m_b) (s - m_b), where
     s = (c / tau) tanh(z / c) is the softcapped, temperature-scaled logit;
  2. combines them into the row's maximum m, normaliser Z and entropy H = log Z - E / Z, and its
     argmax;
  3. draws the sample by inverse CDF: one uniform u per row, the first block whose cumulative mass
     reaches u Z, then the first position inside it (re-reading one block);
  4. writes the probabilities p = exp(s - m - log Z) in bf16 for the self-conditioning GEMM.

Inverse-CDF sampling draws from the same distribution as the Gumbel-max trick of the original
step. Everything after the probabilities (entropy-bound acceptance, history, convergence, soft
embedding) is the original code, unchanged.

Limitation: the step returns no scaled logits, so requests that ask for log-probabilities are not
supported with this patch (roofscope never asks for them).

Book: Decoding at the Ridge, Engine defects:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/engine-defects/
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

BLOCK = 4096


@triton.jit
def _tanh(x):
    # tanh(x) = 1 - 2 / (exp(2x) + 1); saturates correctly for |x| large.
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)


@triton.jit
def _rs_fused_sample_kernel(
    Z_ptr,
    stride_z,
    T_ptr,
    P_ptr,
    stride_p,
    BM_ptr,
    BZ_ptr,
    X_ptr,
    A_ptr,
    H_ptr,
    seed,
    V,
    cap,
    p_start,
    p_end,
    WRITE_P: tl.constexpr,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tau = tl.load(T_ptr + row)
    inv_tau = 1.0 / tau
    offs = tl.arange(0, BLOCK)
    zrow = Z_ptr + row * stride_z
    m = -1.0e30
    Zs = 0.0
    Es = 0.0
    best = -1.0e30
    best_i = tl.zeros((), dtype=tl.int32)
    # ---- pass 1: block statistics, online combination, argmax
    for b in range(NB):
        idx = b * BLOCK + offs
        msk = idx < V
        z = tl.load(zrow + idx, mask=msk, other=0.0).to(tl.float32)
        s = cap * _tanh(z / cap) * inv_tau
        s = tl.where(msk, s, -1.0e30)
        mb = tl.max(s, 0)
        w = tl.where(msk, tl.exp(s - mb), 0.0)
        zb = tl.sum(w, 0)
        eb = tl.sum(w * (s - mb), 0)
        ib = tl.argmax(s, 0)
        tl.store(BM_ptr + row * NB + b, mb)
        tl.store(BZ_ptr + row * NB + b, zb)
        better = mb > best
        best_i = tl.where(better, b * BLOCK + ib, best_i)
        best = tl.where(better, mb, best)
        mn = tl.maximum(m, mb)
        a1 = tl.exp(m - mn)
        a2 = tl.exp(mb - mn)
        Es = a1 * (Es + (m - mn) * Zs) + a2 * (eb + (mb - mn) * zb)
        Zs = a1 * Zs + a2 * zb
        m = mn
    logZ = tl.log(Zs)
    H = logZ - Es / Zs
    tl.store(H_ptr + row, H)
    tl.store(A_ptr + row, best_i.to(tl.int64))
    # ---- pass 2: inverse-CDF sample over block masses, then inside one block
    tot = 0.0
    for b in range(NB):
        tot += tl.load(BZ_ptr + row * NB + b) * tl.exp(
            tl.load(BM_ptr + row * NB + b) - m
        )
    u = tl.rand(seed, row.to(tl.int32))
    target = u * tot
    cum = 0.0
    j = 0
    before = -1.0
    last_nz_j = 0
    last_nz_before = 0.0
    for b in range(NB):
        cb = tl.load(BZ_ptr + row * NB + b) * tl.exp(
            tl.load(BM_ptr + row * NB + b) - m
        )
        nz = cb > 0.0
        last_nz_j = tl.where(nz, b, last_nz_j)
        last_nz_before = tl.where(nz, cum, last_nz_before)
        hit = (before < 0.0) & nz & (cum + cb > target)
        j = tl.where(hit, b, j)
        before = tl.where(hit, cum, before)
        cum += cb
    # Rounding fallback: pick the last block with positive probability mass.
    j = tl.where(before < 0.0, last_nz_j, j)
    before = tl.where(before < 0.0, last_nz_before, before)
    idx = j * BLOCK + offs
    msk = idx < V
    z = tl.load(zrow + idx, mask=msk, other=0.0).to(tl.float32)
    s = cap * _tanh(z / cap) * inv_tau
    w = tl.where(msk, tl.exp(s - m), 0.0)
    cs = tl.cumsum(w, 0)
    first = tl.min(tl.where((w > 0.0) & (before + cs > target), offs, BLOCK), 0)
    last_pos = tl.max(tl.where(w > 0.0, offs, 0), 0)
    pick = tl.where(first < BLOCK, first, last_pos)
    tl.store(X_ptr + row, (j * BLOCK + pick).to(tl.int64))
    # ---- pass 3: probabilities for the soft embedding (bf16)
    if WRITE_P:
        prow = P_ptr + row * stride_p
        shift = m + logZ
        for b in range(NB):
            idx = b * BLOCK + offs
            msk = (idx < V) & (idx >= p_start) & (idx < p_end)
            z = tl.load(zrow + idx, mask=msk, other=0.0).to(tl.float32)
            s = cap * _tanh(z / cap) * inv_tau
            p = tl.exp(s - shift)
            tl.store(prow + (idx - p_start), p.to(tl.bfloat16), mask=msk)


def fused_sample(
    logits: torch.Tensor,
    temp_rows: torch.Tensor,
    cap: float,
    seed: int,
    p_range: tuple[int, int] | None = None,
    write_p: bool = True,
):
    """Rows of raw logits [N, V] (bf16 or fp32) -> (sample, argmax, entropy, probs bf16 or None)."""
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    N, V = logits.shape
    NB = triton.cdiv(V, BLOCK)
    dev = logits.device
    p0, p1 = p_range if p_range is not None else (0, V)
    x = torch.empty(N, dtype=torch.int64, device=dev)
    a = torch.empty(N, dtype=torch.int64, device=dev)
    h = torch.empty(N, dtype=torch.float32, device=dev)
    bm = torch.empty(N, NB, dtype=torch.float32, device=dev)
    bz = torch.empty(N, NB, dtype=torch.float32, device=dev)
    probs = (
        torch.empty(N, p1 - p0, dtype=torch.bfloat16, device=dev)
        if write_p
        else bm
    )
    if N > 0:
        _rs_fused_sample_kernel[(N,)](  # type: ignore[index]
            logits,
            logits.stride(0),
            temp_rows.float().contiguous(),
            probs,
            probs.stride(0),
            bm,
            bz,
            x,
            a,
            h,
            seed,
            V,
            float(cap),
            p0,
            p1,
            WRITE_P=write_p,
            BLOCK=BLOCK,
            NB=NB,
            num_warps=8,
        )
    return x, a, h, (probs if write_p else None)


# ----------------------------------------------------------------------------- engine integration

_STATE: dict[str, Any] = {"cap": None, "calls": 0}
_post_step_compiled: Any = None


def _post_step(
    new_tokens,
    argmax_tokens,
    token_entropy,
    probs,
    decode_slots,
    decode_idx,
    all_slots,
    valid_canvas_len,
    canvas,
    argmax_canvas,
    step_tensor,
    is_encoder_phase,
    confident_tensor,
    sc_embeds,
    embed_weight,
    normalizer,
    history,
    history_len_tensor,
    sampled,
    num_sampled,
    draft_tokens,
    max_denoising_steps: float,
    confidence_threshold: float,
    vocab_size: int,
    CL: int,
    ST: int,
    entropy_bound: float,
    sc_vocab_start: int,
):
    """Phases 3b-7 of vLLM 0.28's _compiled_sample_step, unchanged (single GPU)."""
    num_decode = decode_slots.shape[0]
    device = decode_slots.device
    mean_entropy = token_entropy.mean(dim=-1)
    confident_tensor[decode_slots] = mean_entropy < confidence_threshold
    sorted_ent, sorted_idx = torch.sort(token_entropy, dim=-1)
    cumsum_ent = torch.cumsum(sorted_ent, dim=-1)
    cummax_ent = torch.cummax(sorted_ent, dim=-1).values
    sorted_mask = (cumsum_ent - cummax_ent) <= entropy_bound
    eb_mask = torch.zeros_like(sorted_mask)
    eb_mask.scatter_(1, sorted_idx, sorted_mask)
    is_commit = is_encoder_phase[decode_slots]
    is_denoise = ~is_commit
    cur_step = step_tensor[decode_slots].float()
    new_step_val = torch.where(
        is_denoise,
        (cur_step + 1).to(step_tensor.dtype),
        step_tensor.new_zeros(num_decode),
    )
    step_tensor[decode_slots] = new_step_val
    random_tokens = torch.randint(
        0, vocab_size, (num_decode, CL), device=device, dtype=canvas.dtype
    )
    denoise_canvas = torch.where(eb_mask, new_tokens, random_tokens)
    canvas[decode_slots] = torch.where(
        is_commit.unsqueeze(1), random_tokens, denoise_canvas
    )
    hist_len = history_len_tensor[decode_slots]
    write_pos = hist_len % ST
    for i in range(ST):
        write_here = ((write_pos == i) & is_denoise).unsqueeze(1)
        history[decode_slots, i] = torch.where(
            write_here, argmax_tokens, history[decode_slots, i]
        )
    argmax_canvas[decode_slots] = torch.where(
        is_denoise.unsqueeze(1), argmax_tokens, argmax_canvas[decode_slots]
    )
    new_hist_len = torch.where(
        is_denoise, hist_len + 1, hist_len.new_zeros(num_decode)
    )
    history_len_tensor[decode_slots] = new_hist_len
    sampled[decode_idx] = argmax_canvas[decode_slots].to(
        sampled.dtype
    ) * is_commit.unsqueeze(1).to(sampled.dtype)
    num_sampled[decode_idx] = is_commit.to(
        num_sampled.dtype
    ) * valid_canvas_len.to(num_sampled.dtype)
    ref = history[decode_slots, 0]
    mismatch = torch.zeros(num_decode, device=device, dtype=torch.int32)
    for h in range(1, ST):
        mismatch = (
            mismatch + (ref != history[decode_slots, h]).sum(dim=-1).int()
        )
    stable = mismatch == 0
    step_after = step_tensor[decode_slots]
    converged = (
        stable & confident_tensor[decode_slots] & (new_hist_len >= ST)
    ) | (step_after >= max_denoising_steps)
    is_encoder_phase[decode_slots] = torch.where(
        is_commit, is_commit.new_zeros(num_decode), converged
    )
    sc_keep = (is_denoise & ~is_encoder_phase[decode_slots])[:, None, None]
    soft_embeds = torch.matmul(
        probs, embed_weight[sc_vocab_start : sc_vocab_start + probs.shape[-1]]
    )
    soft_embeds = soft_embeds * normalizer
    sc_embeds[decode_slots] = soft_embeds * sc_keep
    newly_converged = (converged & is_denoise).unsqueeze(1)
    canvas[decode_slots] = torch.where(
        newly_converged, argmax_canvas[decode_slots], canvas[decode_slots]
    )
    draft_tokens[all_slots, :CL] = canvas[all_slots]


def _get_post_step():
    global _post_step_compiled
    if _post_step_compiled is None:
        _post_step_compiled = torch.compile(_post_step, dynamic=True)
    return _post_step_compiled


def fused_sample_step(
    logits,
    decode_slots,
    decode_idx,
    all_slots,
    valid_canvas_len,
    canvas,
    argmax_canvas,
    step_tensor,
    is_encoder_phase,
    confident_tensor,
    sc_embeds,
    embed_weight,
    normalizer,
    history,
    history_len_tensor,
    sampled,
    num_sampled,
    draft_tokens,
    max_denoising_steps,
    t_min,
    t_max,
    confidence_threshold,
    vocab_size,
    CL,
    ST,
    entropy_bound,
    sc_vocab_start,
    sc_vocab_end,
    tp_size,
    tp_group_name,
):
    """Drop-in replacement for vLLM 0.28's _compiled_sample_step (same arguments)."""
    if tp_size != 1:
        raise NotImplementedError(
            "fused sampler: tensor parallelism not supported"
        )
    cap = _STATE["cap"]
    if cap is None:
        raise RuntimeError(
            "fused sampler: logit softcap was not captured before fused_sample_step"
        )
    num_decode = decode_slots.shape[0]
    steps_f = step_tensor[decode_slots].float()
    remaining = (max_denoising_steps - steps_f).clamp(min=1.0)
    temp = (t_min + (t_max - t_min) * (remaining / max_denoising_steps)).clamp(
        min=1e-10
    )
    temp_rows = temp.repeat_interleave(CL)
    _STATE["calls"] = int(_STATE["calls"]) + 1  # type: ignore[arg-type]
    seed = int(torch.randint(0, 2**31 - 1, (1,), device="cpu").item())
    x, a, h, probs = fused_sample(
        logits, temp_rows, float(cap), seed, (sc_vocab_start, sc_vocab_end)
    )  # type: ignore[arg-type]
    assert probs is not None
    _get_post_step()(
        x.view(num_decode, CL),
        a.view(num_decode, CL),
        h.view(num_decode, CL),
        probs.view(num_decode, CL, -1).to(embed_weight.dtype),
        decode_slots,
        decode_idx,
        all_slots,
        valid_canvas_len,
        canvas,
        argmax_canvas,
        step_tensor,
        is_encoder_phase,
        confident_tensor,
        sc_embeds,
        embed_weight,
        normalizer,
        history,
        history_len_tensor,
        sampled,
        num_sampled,
        draft_tokens,
        max_denoising_steps,
        confidence_threshold,
        vocab_size,
        CL,
        ST,
        entropy_bound,
        int(sc_vocab_start),
    )
    return None


def install() -> str:
    """Replace DiffusionGemma's softcap and sampler with the fused kernel."""
    import vllm.model_executor.models.diffusion_gemma as dg

    def _softcap_passthrough(logits, cap):
        _STATE["cap"] = float(cap)
        return logits

    dg._softcap_logits = _softcap_passthrough
    dg._compiled_sample_step = fused_sample_step
    return "sampler: softcap and sample step replaced by the one-sweep kernel"


# ----------------------------------------------------------------------------- reference and test


def reference(logits: torch.Tensor, temp_rows: torch.Tensor, cap: float):
    """The original computation: fp32 softcap, scale, argmax, entropy, probs (no sampling)."""
    s = torch.tanh(logits.float() / cap) * cap / temp_rows[:, None]
    lp = s.log_softmax(-1)
    p = lp.exp()
    return s.argmax(-1), -(p * lp).sum(-1), p


def gumbel_sample(logits: torch.Tensor, temp_rows: torch.Tensor, cap: float):
    """Reference Gumbel-max categorical sampler with softcap and temperature."""
    s = torch.tanh(logits.float() / cap) * cap / temp_rows[:, None]
    u = torch.rand_like(s).clamp(min=1e-20)
    return (s - torch.log(-torch.log(u))).argmax(-1)
