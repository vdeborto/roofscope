"""A two-kernel FP8 MoE for DiffusionGemma's experts (E = 128, top-8, d = 2816, fE = 704).

vLLM's Triton path runs five passes over memory per layer: GEMM1 writes the gate/up product in
BF16, an activation kernel reads it and writes h, a quantisation kernel reads h and writes FP8,
GEMM2 writes one BF16 row per (token, expert) pair, and moe_sum adds the k rows of each token.
Here the work is two kernels:

  gemm1: rows of x (FP8, one scale per token) gathered per expert, times the expert's interleaved
         gate/up weight; the epilogue applies the activation, multiplies gate by up, and writes
         h, either in FP8 with one scale per row and per group of columns, or (the plan the
         engine uses, scale_mode 3) in BF16 followed by a row-wise FP8 quantisation kernel.
         The engine plan also zero-fills the output before GEMM2's atomic additions.
  gemm2: h (FP8, group scales applied per K step) times the expert's down weight; the epilogue
         multiplies by the routing weight and atomically adds the row into the token's output,
         so the k partial outputs never go to memory as separate rows.

Weights are the per-expert per-tensor FP8 weights vLLM's online quantisation produces; gate and
up rows are padded to 768 and interleaved in blocks of G once, at load time, so that one
2G-column tile of GEMM1 holds G gate and the matching G up columns (G = 128 in the engine plan,
`install.py`).

Book: Decoding at the Ridge, Kernel design, MoE kernel:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/kernel-design/#kern-experts
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

GROUP = 64  # columns of h per scale; 704 = 11 * 64


def interleave_w13(
    w13: torch.Tensor, fe: int = 704, g: int = GROUP, fep: int | None = None
) -> torch.Tensor:
    """[E, 2 fE, d] (gate rows then up rows) -> [E, 2 fEp, d] with blocks [gate_j; up_j] of g rows.
    With fEp > fE the gate and up halves are first padded with zero rows to fEp each, which is
    exact: a padded column gives gate = up = 0, hence act(0) * 0 = 0.
    """
    E, two_fe, d = w13.shape
    fep = fep or fe
    gate, up = w13[:, :fe], w13[:, fe:]
    if fep > fe:
        z = torch.zeros(E, fep - fe, d, device=w13.device, dtype=w13.dtype)
        gate, up = torch.cat([gate, z], 1), torch.cat([up, z], 1)
    gate = gate.reshape(E, fep // g, g, d)
    up = up.reshape(E, fep // g, g, d)
    return torch.stack([gate, up], dim=2).reshape(E, 2 * fep, d).contiguous()


def pad_w2(w2: torch.Tensor, fep: int) -> torch.Tensor:
    """[E, d, fE] -> [E, d, fEp] with zero columns (they meet the zero columns of h)."""
    E, d, fe = w2.shape
    if fep == fe:
        return w2
    z = torch.zeros(E, d, fep - fe, device=w2.device, dtype=w2.dtype)
    return torch.cat([w2, z], 2).contiguous()


@triton.jit
def _gelu_tanh(x):
    # 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), tanh(u) = 2 sigmoid(2u) - 1
    u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return x * tl.sigmoid(2.0 * u)


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _gemm1_kernel(
    xq_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    sorted_ptr,
    eid_ptr,
    npad_ptr,
    h_ptr,
    hs_ptr,
    n_assign,
    EM,
    Kd: tl.constexpr,
    TWO_FE: tl.constexpr,
    TOPK: tl.constexpr,
    NG: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    ACT: tl.constexpr,
    STAGES: tl.constexpr,
    H_FP8: tl.constexpr,
    FE_REAL: tl.constexpr,
    TILED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(EM, BM)
    num_n: tl.constexpr = TWO_FE // BN
    # grouped launch order: GROUP_M row tiles share the same weight columns while they are in L2
    per_group = GROUP_M * num_n
    gid = pid // per_group
    first_m = gid * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % per_group) % gsize
    pid_n = (pid % per_group) // gsize
    if TILED:
        # explicit tile table: eid_ptr = [(first row, expert)] per tile, npad_ptr = number of tiles
        if pid_m >= tl.load(npad_ptr):
            return
        e = tl.load(eid_ptr + 2 * pid_m + 1).to(tl.int64)
        rows = tl.load(eid_ptr + 2 * pid_m) + tl.arange(0, BM)
    else:
        if pid_m * BM >= tl.load(npad_ptr):
            return
        e = tl.load(eid_ptr + pid_m).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
    sid = tl.load(sorted_ptr + rows)
    valid = sid < n_assign
    tok = tl.where(valid, sid // TOPK, 0).to(tl.int64)
    offs_k = tl.arange(0, BK)
    offs_n = pid_n * BN + tl.arange(0, BN)
    a_ptrs = xq_ptr + tok[:, None] * Kd + offs_k[None, :]
    b_ptrs = (
        w_ptr
        + e * TWO_FE * Kd
        + offs_n[None, :].to(tl.int64) * Kd
        + offs_k[:, None]
    )
    # padded weight rows (gate/up columns >= FE_REAL) are zero: do not read them
    n_real = (pid_n * (BN // 2) + tl.arange(0, BN) % (BN // 2)) < FE_REAL
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, Kd, BK, num_stages=STAGES):
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_real[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK
    xs = tl.load(xs_ptr + tok, mask=valid, other=0.0)
    acc = acc * (xs[:, None] * tl.load(ws_ptr + e))
    # columns [0, BN/2) are gate, [BN/2, BN) the matching up columns
    acc3 = tl.reshape(acc, (BM, 2, BN // 2))
    gate, up = tl.split(tl.permute(acc3, (0, 2, 1)))
    if ACT == 0:
        h = _gelu_tanh(gate) * up
    elif ACT == 1:
        h = _silu(gate) * up
    else:
        h = 0.5 * gate * (1.0 + tl.math.erf(gate * 0.7071067811865476)) * up
    cols = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    if H_FP8:
        amax = tl.max(tl.abs(h), axis=1)
        s = tl.maximum(amax, 1e-12) / 448.0
        hq = (h / s[:, None]).to(h_ptr.dtype.element_ty)
        tl.store(
            h_ptr + rows[:, None].to(tl.int64) * (TWO_FE // 2) + cols[None, :],
            hq,
        )
        tl.store(hs_ptr + rows.to(tl.int64) * NG + pid_n, s)
    else:
        # BF16 h; a row-wise FP8 quantisation pass follows (one scale per row of 704 columns)
        tl.store(
            h_ptr + rows[:, None].to(tl.int64) * (TWO_FE // 2) + cols[None, :],
            h.to(h_ptr.dtype.element_ty),
        )


@triton.jit
def _gemm2_kernel(
    h_ptr,
    hs_ptr,
    w_ptr,
    ws_ptr,
    sorted_ptr,
    eid_ptr,
    npad_ptr,
    tw_ptr,
    out_ptr,
    n_assign,
    EM,
    Dd: tl.constexpr,
    FE: tl.constexpr,
    TOPK: tl.constexpr,
    NG: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
    ATOMIC: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    FE_REAL: tl.constexpr,
    TILED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(EM, BM)
    num_n: tl.constexpr = Dd // BN
    per_group = GROUP_M * num_n
    gid = pid // per_group
    first_m = gid * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % per_group) % gsize
    pid_n = (pid % per_group) // gsize
    if TILED:
        if pid_m >= tl.load(npad_ptr):
            return
        e = tl.load(eid_ptr + 2 * pid_m + 1).to(tl.int64)
        rows = tl.load(eid_ptr + 2 * pid_m) + tl.arange(0, BM)
    else:
        if pid_m * BM >= tl.load(npad_ptr):
            return
        e = tl.load(eid_ptr + pid_m).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
    sid = tl.load(sorted_ptr + rows)
    valid = sid < n_assign
    offs_k = tl.arange(0, BK)
    offs_n = pid_n * BN + tl.arange(0, BN)
    a_ptrs = h_ptr + rows[:, None].to(tl.int64) * FE + offs_k[None, :]
    b_ptrs = (
        w_ptr
        + e * Dd * FE
        + offs_n[None, :].to(tl.int64) * FE
        + offs_k[:, None]
    )
    s_ptrs = hs_ptr + rows.to(tl.int64) * NG
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if SCALE_MODE == 0:
        # one scale per row and 64-column group: rescale each partial product (exact)
        for kk in tl.range(0, NG, num_stages=STAGES):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            s = tl.load(s_ptrs + kk)
            acc += tl.dot(a, b) * s[:, None]
            a_ptrs += BK
            b_ptrs += BK
        rscale = tl.full((BM,), 1.0, tl.float32)
    elif SCALE_MODE == 1:
        # bring every group to the row's largest scale in registers, so the K loop is one
        # uninterrupted accumulation and the row scale is applied once in the epilogue
        gi = tl.arange(0, 16)
        sg = tl.load(
            s_ptrs[:, None] + gi[None, :], mask=gi[None, :] < NG, other=0.0
        )
        rscale = tl.maximum(tl.max(sg, axis=1), 1e-30)
        for kk in tl.range(0, NG, num_stages=STAGES):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            f = tl.load(s_ptrs + kk) / rscale
            a = (a.to(tl.float32) * f[:, None]).to(h_ptr.dtype.element_ty)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK
    elif SCALE_MODE == 3:
        # one scale per row (row-wise quantised h): plain FP8 accumulation, scale in the epilogue
        for kk in tl.range(0, FE // BK, num_stages=STAGES):
            a = tl.load(a_ptrs)
            b = tl.load(
                b_ptrs, mask=(kk * BK + offs_k)[:, None] < FE_REAL, other=0.0
            )
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK
        rscale = tl.load(hs_ptr + rows.to(tl.int64))
    else:
        # timing only: no scaling inside the loop (wrong numerics)
        for _kk in tl.range(0, NG, num_stages=STAGES):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK
        rscale = tl.full((BM,), 1.0, tl.float32)
    tw = tl.load(tw_ptr + tl.where(valid, sid, 0), mask=valid, other=0.0)
    acc = acc * ((tw * rscale)[:, None] * tl.load(ws_ptr + e))
    tok = tl.where(valid, sid // TOPK, 0).to(tl.int64)
    o_ptrs = out_ptr + tok[:, None] * Dd + offs_n[None, :]
    if ATOMIC:
        tl.atomic_add(
            o_ptrs,
            acc.to(out_ptr.dtype.element_ty),
            mask=valid[:, None],
            sem="relaxed",
        )
    else:
        tl.store(
            out_ptr
            + tl.where(valid, sid, 0).to(tl.int64)[:, None] * Dd
            + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=valid[:, None],
        )


@triton.jit
def _quant_rows_kernel(x_ptr, q_ptr, s_ptr, D: tl.constexpr, BD: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BD)
    m = offs < D
    x = tl.load(x_ptr + r * D + offs, mask=m, other=0.0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x)), 1e-12) / 448.0
    tl.store(q_ptr + r * D + offs, (x / s).to(q_ptr.dtype.element_ty), mask=m)
    tl.store(s_ptr + r, s)


@triton.jit
def _quant_rows_multi(
    x_ptr, q_ptr, s_ptr, N, D: tl.constexpr, BD: tl.constexpr, R: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    offs = tl.arange(0, BD)
    m = (r[:, None] < N) & (offs[None, :] < D)
    x = tl.load(x_ptr + r[:, None] * D + offs[None, :], mask=m, other=0.0).to(
        tl.float32
    )
    s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 448.0
    tl.store(
        q_ptr + r[:, None] * D + offs[None, :],
        (x / s[:, None]).to(q_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(s_ptr + r, s, mask=r < N)


def quant_rows(x: torch.Tensor):
    """Per-row (per-token) FP8 quantisation in one pass: read x once, write q and one scale."""
    if not x.is_contiguous():
        x = x.contiguous()
    N, D = x.shape
    q = torch.empty(N, D, device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(N, device=x.device, dtype=torch.float32)
    BD = triton.next_power_of_2(D)
    if D >= 2048:
        _quant_rows_kernel[(N,)](x, q, s, D=D, BD=BD, num_warps=8)  # type: ignore[index]
    else:
        R = 8
        _quant_rows_multi[(triton.cdiv(N, R),)](  # type: ignore[index]
            x, q, s, N, D=D, BD=BD, R=R, num_warps=8
        )
    return q, s


def per_token_quant(x: torch.Tensor):
    """Reference per-row FP8 quantization returning (quantized, scale)."""
    s = x.abs().amax(dim=1).float().clamp_min(1e-12) / 448.0
    return (x.float() / s[:, None]).to(torch.float8_e4m3fn), s


@dataclass(frozen=True)
class Plan:
    """Tile sizes and options of the two kernels for one range of batch sizes.

    Suffix 1 is GEMM1 (gate/up), suffix 2 is GEMM2 (down).
    """

    bm1: int = 64  # rows (token, expert pairs) per tile
    bn1: int = 128  # columns per tile; must be 2 g (g gate and g up columns)
    bk1: int = 128  # K step
    st1: int = 4  # software-pipelining stages
    gm1: int = 8  # tiles grouped along M for L2 reuse
    w1: int = 4  # warps per program
    r1: int | None = (
        None  # register cap per thread (Triton's maxnreg), None: Triton's choice
    )
    bm2: int = 64
    bn2: int = 128
    bk2: int | None = None  # K step of GEMM2, None: g
    st2: int = 4
    gm2: int = 8
    w2: int = 4
    r2: int | None = None
    out_dtype: str = (
        "bf16"  # dtype of the atomically accumulated output: bf16 or fp32
    )
    atomic: bool = True  # GEMM2 adds into the token's row (else writes k rows and sums them)
    scale_mode: int = 0  # how GEMM2 applies h's scales: 0, 1 (group scales) or 3 (one per row)
    triton_quant: bool = (
        True  # quantise x with this file's kernel (else vLLM's per-token quant)
    )
    g: int = 64  # columns of h per gate/up block and per scale group
    fep: int = 704  # expert width after padding
    fe_real: int = 704  # expert width before padding
    mask_pad: bool = (
        False  # mask the padded columns' weights instead of reading zeros
    )

    @property
    def out_torch(self) -> torch.dtype:
        """Return the torch dtype corresponding to out_dtype."""
        return {"fp32": torch.float32, "bf16": torch.bfloat16}[self.out_dtype]


def moe(
    x,
    topk_w,
    topk_ids,
    w13i,
    w2,
    s13,
    s2,
    plan: Plan,
    align,
    act: int = 0,
    xq=None,
    out=None,
):
    """X [N, d] bf16; topk_* [N, k]; w13i interleaved [E, 2 fE, d] fp8; w2 [E, d, fE] fp8;
    s13, s2 [E] fp32. Returns [N, d] in out/bf16 dtype. `align` = vLLM's moe_align_block_size.
    """
    N, d = x.shape
    E, two_fe, _ = w13i.shape
    fe = two_fe // 2  # padded width fEp
    k = topk_ids.shape[1]
    ng = fe // plan.g
    bk2 = plan.bk2 or plan.g
    if plan.bn1 != 2 * plan.g or plan.bm1 != plan.bm2 or w2.shape[2] != fe:
        raise ValueError("moe_ws: incompatible plan/weight dimensions")
    if d % plan.bk1 != 0 or d % plan.bn2 != 0 or fe % bk2 != 0:
        raise ValueError(
            f"moe_ws: dims (d={d}, fe={fe}) must divide plan tiles ({plan.bk1}, {plan.bn2}, {bk2})"
        )
    if plan.scale_mode == 1 and ng > 16:
        raise ValueError(
            f"moe_ws: scale_mode=1 supports at most 16 groups, got {ng}"
        )
    if plan.scale_mode in (0, 1) and bk2 != plan.g:
        raise ValueError(
            f"moe_ws: scale_mode={plan.scale_mode} requires bk2 == g ({plan.g}), got {bk2}"
        )
    if xq is None:
        xq, xs = quant_rows(x) if plan.triton_quant else per_token_quant(x)
    else:
        xq, xs = xq
    sorted_ids, eids, npad = align(topk_ids, plan.bm1, E)
    EM = sorted_ids.numel()
    rowq = plan.scale_mode == 3
    h = torch.empty(
        EM,
        fe,
        device=x.device,
        dtype=torch.bfloat16 if rowq else torch.float8_e4m3fn,
    )
    hs = (
        torch.empty(1, device=x.device, dtype=torch.float32)
        if rowq
        else torch.empty(EM, ng, device=x.device, dtype=torch.float32)
    )
    grid1 = (triton.cdiv(EM, plan.bm1) * (two_fe // plan.bn1),)
    _gemm1_kernel[grid1](  # type: ignore[index]
        xq,
        xs,
        w13i,
        s13,
        sorted_ids,
        eids,
        npad,
        h,
        hs,
        N * k,
        EM,
        Kd=d,
        TWO_FE=two_fe,
        TOPK=k,
        NG=ng,
        BM=plan.bm1,
        BN=plan.bn1,
        BK=plan.bk1,
        GROUP_M=plan.gm1,
        ACT=act,
        STAGES=plan.st1,
        H_FP8=not rowq,
        FE_REAL=plan.fe_real if plan.mask_pad else fe,
        num_warps=plan.w1,
        **({"maxnreg": plan.r1} if plan.r1 else {}),
    )
    if rowq:
        h, hs = quant_rows(h)
        ng = 1
    out_given = out is not None
    target_dtype = (
        out.dtype
        if out is not None
        else (x.dtype if x.dtype != torch.float8_e4m3fn else plan.out_torch)
    )
    if plan.atomic:
        if out is None:
            work_out = torch.zeros(N, d, device=x.device, dtype=plan.out_torch)
        else:
            out.zero_()
            work_out = out
    else:
        work_out = torch.empty(N * k, d, device=x.device, dtype=plan.out_torch)
    grid2 = (triton.cdiv(EM, plan.bm2) * (d // plan.bn2),)
    _gemm2_kernel[grid2](  # type: ignore[index]
        h,
        hs,
        w2,
        s2,
        sorted_ids,
        eids,
        npad,
        topk_w.reshape(-1).float(),
        work_out,
        N * k,
        EM,
        Dd=d,
        FE=fe,
        TOPK=k,
        NG=ng,
        BM=plan.bm2,
        BN=plan.bn2,
        BK=bk2,
        GROUP_M=plan.gm2,
        STAGES=plan.st2,
        ATOMIC=plan.atomic,
        SCALE_MODE=plan.scale_mode,
        FE_REAL=plan.fe_real if plan.mask_pad else fe,
        num_warps=plan.w2,
        **({"maxnreg": plan.r2} if plan.r2 else {}),
    )
    if plan.atomic:
        return (
            work_out
            if (out_given or work_out.dtype == target_dtype)
            else work_out.to(target_dtype)
        )
    reduced = work_out.view(N, k, d).sum(dim=1).to(target_dtype)
    if out is not None:
        out.copy_(reduced)
        return out
    return reduced
