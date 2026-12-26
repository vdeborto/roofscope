"""GPU self-tests of the plugins (sampler, window, hd512) and attention microbenchmarks.

Each test returns JSON; run in the GPU image with `python -m roofscope.plugins.selftest NAME`, whose
last printed line is `RESULT <json>`.

    python -m roofscope.plugins.selftest sampler          one-sweep sampler: exactness, distribution, time
    python -m roofscope.plugins.selftest window [patched] FA4 window attention vs a reference, and its time
    python -m roofscope.plugins.selftest hd512            FA4 tile configurations for head dimension 512
    python -m roofscope.plugins.selftest attn512          paired-CTA attention kernel vs an FP32 reference
    python -m roofscope.plugins.selftest moe_ws           two-kernel FP8 experts vs an FP32 reference

`window patched` applies the window patch to the installed wheel first, so run the unpatched test
in a separate process before the patched one.
"""

from __future__ import annotations

import json
import math
import sys
import time
from functools import partial
from typing import Any


def _first(fn, *args, **kwargs):
    """The first output of `fn` (FlashAttention 4 returns the output and the log-sum-exp)."""
    return fn(*args, **kwargs)[0]


def _timeit(fn, n=10, warm=3):
    import torch

    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2 * n)]
    for i in range(n):
        ev[2 * i].record()
        fn()
        ev[2 * i + 1].record()
    torch.cuda.synchronize()
    ts = sorted(ev[2 * i].elapsed_time(ev[2 * i + 1]) for i in range(n))
    return ts[len(ts) // 2]  # median, ms


def _chi2_p(stat: float, dof: int) -> float:
    try:
        from scipy.stats import chi2

        return float(chi2.sf(stat, dof))
    except Exception:  # Wilson-Hilferty
        z = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(
            2 / (9 * dof)
        )
        return 0.5 * math.erfc(z / math.sqrt(2))


def test_sampler() -> dict:
    """Check fused sampler accuracy, distribution, and speed vs. reference."""
    import torch

    from roofscope.plugins.dgemma import sampler as S

    torch.manual_seed(0)
    dev = "cuda"
    cap = 30.0
    out: dict = {}
    # 1. exactness on realistic shapes
    N, V = 512, 262144
    z = (torch.randn(N, V, device=dev) * 6).to(torch.bfloat16)
    t = 0.4 + 0.4 * torch.rand(N, device=dev)
    x, a, h, p = S.fused_sample(z, t, cap, seed=1)
    assert p is not None
    ra, rh, rp = S.reference(z, t, cap)
    out["argmax_equal"] = float((a == ra).float().mean())
    out["entropy_max_rel_err"] = float(
        ((h - rh).abs() / rh.abs().clamp(min=1e-6)).max()
    )
    out["probs_max_abs_err"] = float((p.float() - rp).abs().max())
    out["probs_rowsum_max_dev"] = float((p.float().sum(-1) - 1).abs().max())
    out["sample_in_range"] = bool(((x >= 0) & (x < V)).all())
    # 2. distribution: one peaked row repeated, fused vs Gumbel, chi-squared against p
    V2, N2 = 8192, 200_000
    row = (torch.randn(1, V2, device=dev) * 4).to(torch.bfloat16)
    zz = row.expand(N2, V2).contiguous()
    tt = torch.full((N2,), 0.6, device=dev)
    _, _, p2 = S.reference(row, tt[:1], cap)
    p2 = p2[0].double()
    for name, xs in (
        ("fused", S.fused_sample(zz, tt, cap, seed=7, write_p=False)[0]),
        ("gumbel", S.gumbel_sample(zz, tt, cap)),
    ):
        cnt = torch.bincount(xs, minlength=V2).double()
        exp = p2 * N2
        big = exp >= 5
        has_tail = bool((~big).any())
        stat = float(
            (((cnt[big] - exp[big]) ** 2) / exp[big]).sum()
            + (
                ((cnt[~big].sum() - exp[~big].sum()) ** 2)
                / max(float(exp[~big].sum()), 1e-9)
                if has_tail
                else 0.0
            )
        )
        dof = int(big.sum()) - (0 if has_tail else 1)
        out[f"chi2_{name}"] = {
            "stat": stat,
            "dof": dof,
            "p": _chi2_p(stat, dof),
        }
    del zz

    # 3. time at TD batch 1 and 16 (N = 256 B rows): fused vs the original fp32 pipeline
    @torch.compile(dynamic=True)
    def orig(zb, tb):
        s = torch.tanh(zb.float() / cap) * cap
        scaled = s / tb[:, None]
        u = torch.rand_like(scaled).clamp(min=1e-20)
        noisy = scaled - torch.log(-torch.log(u))
        nt = noisy.argmax(-1)
        am = scaled.argmax(-1)
        lp = scaled.log_softmax(-1)
        pr = lp.exp()
        ent = -(pr * lp).sum(-1)
        return nt, am, ent, pr.to(torch.bfloat16)

    for B in (1, 16):
        N3 = 256 * B
        z3 = (torch.randn(N3, V, device=dev) * 6).to(torch.bfloat16)
        t3 = 0.4 + 0.4 * torch.rand(N3, device=dev)
        out[f"time_B{B}"] = {
            "original_ms": _timeit(partial(orig, z3, t3), n=5),
            "fused_ms": _timeit(
                partial(S.fused_sample, z3, t3, cap, seed=3), n=5
            ),
            "fused_no_probs_ms": _timeit(
                partial(S.fused_sample, z3, t3, cap, seed=3, write_p=False), n=5
            ),
            "read_once_ms": _timeit(partial(torch.sum, z3, -1), n=5),
        }
        del z3
        torch.cuda.empty_cache()
    return out


def _attn_ref(q, k, v, S, w, causal, scale):
    """q: [256, Hq, d], k/v: [S, Hk, d]; queries are the last 256 positions."""
    import torch

    Hq, Hk = q.shape[1], k.shape[1]
    rep = Hq // Hk
    kk = k.repeat_interleave(rep, 1).float()
    vv = v.repeat_interleave(rep, 1).float()
    qi = torch.arange(S - q.shape[0], S, device=q.device)[:, None]
    kj = torch.arange(S, device=q.device)[None, :]
    allowed = (qi - kj).abs() <= w
    if causal:
        allowed &= kj <= qi
    sc = torch.einsum("qhd,khd->hqk", q.float(), kk) * scale
    sc = sc.masked_fill(~allowed[None], float("-inf"))
    return torch.einsum("hqk,khd->qhd", sc.softmax(-1), vv)


def test_window(patched: bool) -> dict:
    """Check sliding-window attention with dynamic_causal (unpatched/patched)."""
    import torch

    if patched:
        from roofscope.plugins.dgemma.source_patches import patch_window

        msg = [patch_window()]
    else:
        msg = []
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    torch.manual_seed(0)
    dev = "cuda"
    Hq, Hk, d, w, k_canvas = 16, 8, 256, 1023, 256
    scale = d**-0.5
    out: dict = {"patched": patched, "patch": msg, "cases": [], "timing": []}
    lens = [4352, 1500, 9000, 2300]
    flags_sets = [[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]]
    for splits in (1, 3):
        for flags in flags_sets:
            qs, ks, vs = [], [], []
            for S in lens:
                qs.append(
                    torch.randn(
                        k_canvas, Hq, d, device=dev, dtype=torch.bfloat16
                    )
                )
                ks.append(
                    torch.randn(S, Hk, d, device=dev, dtype=torch.bfloat16)
                )
                vs.append(
                    torch.randn(S, Hk, d, device=dev, dtype=torch.bfloat16)
                )
            q = torch.cat(qs)
            k = torch.cat(ks)
            v = torch.cat(vs)
            cq = torch.tensor(
                [0] + [k_canvas * (i + 1) for i in range(len(lens))],
                device=dev,
                dtype=torch.int32,
            )
            ck = torch.tensor(
                [0, *list(torch.tensor(lens).cumsum(0).tolist())],
                device=dev,
                dtype=torch.int32,
            )
            dc = torch.tensor(flags, device=dev, dtype=torch.int32)
            o = _flash_attn_fwd(
                q,
                k,
                v,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=k_canvas,
                max_seqlen_k=max(lens),
                softmax_scale=scale,
                causal=False,
                dynamic_causal=dc,
                window_size_left=w,
                window_size_right=w,
                num_splits=splits,
            )[0]
            errs = []
            for i, S in enumerate(lens):
                ref = _attn_ref(
                    qs[i], ks[i], vs[i], S, w, bool(flags[i]), scale
                )
                errs.append(
                    float(
                        (o[k_canvas * i : k_canvas * (i + 1)].float() - ref)
                        .abs()
                        .max()
                    )
                )
            out["cases"].append(
                {"splits": splits, "flags": flags, "max_abs_err": errs}
            )
    # timing: one bidirectional sequence, growing context, batch 1 and 8
    for B in (1, 8):
        for C in (1024, 4096, 16384, 65536):
            S = C + 1536
            q = torch.randn(
                B * k_canvas, Hq, d, device=dev, dtype=torch.bfloat16
            )
            k = torch.randn(B * S, Hk, d, device=dev, dtype=torch.bfloat16)
            v = torch.randn(B * S, Hk, d, device=dev, dtype=torch.bfloat16)
            cq = (
                torch.arange(0, B + 1, device=dev, dtype=torch.int32) * k_canvas
            )
            ck = torch.arange(0, B + 1, device=dev, dtype=torch.int32) * S
            row: dict[str, Any] = {"B": B, "C": C}
            for name, fl in (("bidirectional", 0), ("causal", 1)):
                dc = torch.full((B,), fl, device=dev, dtype=torch.int32)
                row[name + "_ms"] = _timeit(
                    partial(
                        _flash_attn_fwd,
                        q,
                        k,
                        v,
                        cu_seqlens_q=cq,
                        cu_seqlens_k=ck,
                        max_seqlen_q=k_canvas,
                        max_seqlen_k=S,
                        softmax_scale=scale,
                        causal=False,
                        dynamic_causal=dc,
                        window_size_left=w,
                        window_size_right=w,
                    ),
                    n=10,
                )
            out["timing"].append(row)
            del q, k, v
    return out


def test_hd512() -> dict:
    """Global layers: head dim 512, 16 query heads, 2 KV heads, bidirectional canvas of 256."""
    import torch
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    torch.manual_seed(0)
    dev = "cuda"
    Hq, Hk, d, kc = 16, 2, 512, 256
    scale = 1.0
    configs = [
        {
            "tile_mn": None,
            "mma_pv_is_rs": None,
            "intra_wg_overlap": None,
        },  # default (64, 64, F, T)
        {"tile_mn": (64, 64), "mma_pv_is_rs": True, "intra_wg_overlap": True},
        {"tile_mn": (64, 64), "mma_pv_is_rs": False, "intra_wg_overlap": False},
        {"tile_mn": (64, 96), "mma_pv_is_rs": False, "intra_wg_overlap": True},
        {"tile_mn": (64, 128), "mma_pv_is_rs": False, "intra_wg_overlap": True},
        {"tile_mn": (128, 64), "mma_pv_is_rs": False, "intra_wg_overlap": True},
        {"tile_mn": (128, 32), "mma_pv_is_rs": False, "intra_wg_overlap": True},
        {"tile_mn": (128, 64), "mma_pv_is_rs": True, "intra_wg_overlap": True},
        {"tile_mn": (64, 32), "mma_pv_is_rs": False, "intra_wg_overlap": True},
    ]
    shapes = [(1, 16384), (1, 65536), (8, 16384), (16, 4096)]
    out = {
        "shapes": [],
        "configs": [
            {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}
            for c in configs
        ],
    }
    for B, C in shapes:
        S = C + 1536
        q = torch.randn(B * kc, Hq, d, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B * S, Hk, d, device=dev, dtype=torch.bfloat16)
        v = k  # attention_k_eq_v
        cq = torch.arange(0, B + 1, device=dev, dtype=torch.int32) * kc
        ck = torch.arange(0, B + 1, device=dev, dtype=torch.int32) * S
        dc = torch.zeros(B, device=dev, dtype=torch.int32)
        flops = 4 * Hq * kc * S * d * B
        rows = []
        ref = None
        for cfg in configs:
            kw = {kk: vv for kk, vv in cfg.items() if vv is not None}

            f = partial(
                _first,
                _flash_attn_fwd,
                q,
                k,
                v,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=kc,
                max_seqlen_k=S,
                softmax_scale=scale,
                causal=True,
                dynamic_causal=dc,
                **kw,
            )
            try:
                t0 = time.time()
                o = f()
                torch.cuda.synchronize()
                comp = time.time() - t0
                if ref is None:
                    ref = o.float()
                err = float((o.float() - ref).abs().max())
                ms = _timeit(f, n=10)
                rows.append(
                    {
                        "ms": ms,
                        "tflops": flops / ms / 1e9,
                        "compile_s": comp,
                        "max_abs_diff_vs_default": err,
                    }
                )
            except Exception as e:
                rows.append({"error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(
                json.dumps(
                    {
                        "B": B,
                        "C": C,
                        "cfg": out["configs"][len(rows) - 1],
                        **rows[-1],
                    }
                ),
                flush=True,
            )
        out["shapes"].append({"B": B, "C": C, "flops": flops, "rows": rows})
        del q, k, ref
        torch.cuda.empty_cache()
    return out


def attn_one(d: int, hkv: int, B: int, C: int, iters: int = 5) -> dict:
    """Run one bidirectional canvas attention shape a few times (for Nsight Compute)."""
    import torch
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    torch.manual_seed(0)
    Hq, kc, S = 16, 256, C + 1536
    q = torch.randn(B * kc, Hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B * S, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B * S, hkv, d, device="cuda", dtype=torch.bfloat16)
    cq = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * kc
    ck = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * S
    dc = torch.zeros(B, device="cuda", dtype=torch.int32)
    f = lambda: _flash_attn_fwd(
        q,
        k,
        v,
        cu_seqlens_q=cq,
        cu_seqlens_k=ck,
        max_seqlen_q=kc,
        max_seqlen_k=S,
        softmax_scale=d**-0.5,
        causal=True,
        dynamic_causal=dc,
    )[0]
    ms = _timeit(f, n=iters, warm=2)
    flops = 4 * Hq * kc * S * d * B
    return {
        "d": d,
        "hkv": hkv,
        "B": B,
        "C": C,
        "ms": ms,
        "tflops": flops / ms / 1e9,
    }


def hd512_stages() -> dict:
    """Head dimension 512 with two K/V pipeline stages (FA4 forces one when d > 256). Edits the
    installed interface.py in this process's container before importing it.
    """
    from roofscope.plugins.dgemma import source_patches

    f = source_patches._pkg_file("vllm", "vllm_flash_attn/cute/interface.py")
    src = f.read_text()
    old = "num_stages=1 if any(d > 256 for d in [head_dim, head_dim_v]) else 2,"
    new = "num_stages=int(__import__('os').environ.get('RS_FA_STAGES', '0')) or (1 if any(d > 256 for d in [head_dim, head_dim_v]) else 2),"
    if new not in src:
        if src.count(old) != 1:
            raise RuntimeError("hd512_stages: stage rule not found")
        source_patches._backup(f)
        f.write_text(src.replace(old, new))
    source_patches._drop_bytecode(f)
    import os

    import torch
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    torch.manual_seed(0)
    Hq, Hk, d, kc = 16, 2, 512, 256
    out = {"rows": []}
    for B, C in ((1, 16384), (8, 16384), (16, 4096)):
        S = C + 1536
        q = torch.randn(B * kc, Hq, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B * S, Hk, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B * S, Hk, d, device="cuda", dtype=torch.bfloat16)
        cq = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * kc
        ck = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * S
        dc = torch.zeros(B, device="cuda", dtype=torch.int32)
        flops = 4 * Hq * kc * S * d * B
        ref = None
        for stages, tile, rs in (
            (0, None, None),
            (2, (64, 32), False),
            (2, (64, 32), True),
            (1, (64, 32), False),
            (2, (64, 48), False),
        ):
            os.environ["RS_FA_STAGES"] = str(stages)
            kw = (
                {}
                if tile is None
                else {
                    "tile_mn": tile,
                    "mma_pv_is_rs": rs,
                    "intra_wg_overlap": True,
                }
            )
            f_ = partial(
                _first,
                _flash_attn_fwd,
                q,
                k,
                v,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=kc,
                max_seqlen_k=S,
                softmax_scale=d**-0.5,
                causal=True,
                dynamic_causal=dc,
                **kw,
            )
            row = {"B": B, "C": C, "stages": stages, "tile": tile, "rs": rs}
            try:
                o = f_().float()
                if ref is None:
                    ref = o
                row["max_abs_diff"] = float((o - ref).abs().max())
                ms = _timeit(f_, n=10)
                row.update(ms=ms, tflops=flops / ms / 1e9)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
        del q, k, v
        torch.cuda.empty_cache()
    return out


def window_fa3() -> dict:
    """Window layers (head dim 256, window 1,023 each side, 256-query canvas): FlashAttention 3 with a
    single causal flag per call against FlashAttention 4 with per-request flags, bidirectional and
    causal, batch 1 to 32. FA3 is the mature Hopper kernel; vLLM uses FA4 only for per-request flags.
    """
    from roofscope.plugins.dgemma.source_patches import patch_window

    # Source patch must run BEFORE importing vLLM's FlashAttention module.
    patch_window()

    import torch
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    torch.manual_seed(0)
    Hq, Hk, d, w, kc = 16, 8, 256, 1023, 256
    out = {"rows": []}
    for B in (1, 4, 16, 32):
        S = 4096 + 1536
        q = torch.randn(B * kc, Hq, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B * S, Hk, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B * S, Hk, d, device="cuda", dtype=torch.bfloat16)
        cq = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * kc
        ck = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * S
        flops = (
            4 * Hq * kc * (2 * w + 1) * d * B
        )  # exact window pairs, bidirectional (upper bound)
        for causal in (False, True):
            dc = torch.full((B,), int(causal), device="cuda", dtype=torch.int32)
            f4 = partial(
                _first,
                _flash_attn_fwd,
                q,
                k,
                v,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=kc,
                max_seqlen_k=S,
                softmax_scale=d**-0.5,
                causal=False,
                dynamic_causal=dc,
                window_size_left=w,
                window_size_right=w,
            )
            f3 = partial(
                flash_attn_varlen_func,
                q,
                k,
                v,
                max_seqlen_q=kc,
                cu_seqlens_q=cq,
                max_seqlen_k=S,
                cu_seqlens_k=ck,
                softmax_scale=d**-0.5,
                causal=causal,
                window_size=[w, 0 if causal else w],
                fa_version=3,
            )
            row = {"B": B, "causal": causal}
            try:
                o4, o3 = f4().float(), f3().float()
                row["max_abs_diff"] = float((o4 - o3).abs().max())
                row["fa4_ms"] = _timeit(f4, n=10)
                row["fa3_ms"] = _timeit(f3, n=10)
                row["fa4_tflops"] = flops / row["fa4_ms"] / 1e9
                row["fa3_tflops"] = flops / row["fa3_ms"] / 1e9
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
    return out


# ----------------------------------------------------------------------------- the two kernels


def _paged(k, v, B: int, S: int, page: int):
    """K and V of B sequences of S tokens laid out in shuffled pages of `page` tokens, as the
    engine's paged KV cache holds them: ([pages, page, heads, d] x 2, block table [B, pages]).
    """
    import torch

    pages = -(-S // page)
    heads, d = k.shape[-2], k.shape[-1]
    perm = torch.randperm(B * pages, device=k.device)
    kp = torch.zeros(B, pages * page, heads, d, device=k.device, dtype=k.dtype)
    vp = torch.zeros_like(kp)
    kp[:, :S], vp[:, :S] = k.view(B, S, heads, d), v.view(B, S, heads, d)
    kc = torch.empty(B * pages, page, heads, d, device=k.device, dtype=k.dtype)
    vc = torch.empty_like(kc)
    kc[perm], vc[perm] = (
        kp.view(B * pages, page, heads, d),
        vp.view(B * pages, page, heads, d),
    )
    return kc, vc, perm.view(B, pages).to(torch.int32)


def _canvas_reference(q, k, v, B: int, S: int, canvas: int, causal: bool):
    """FP32 attention of each canvas query over all S keys of its sequence (causal: bottom-right
    aligned, so the canvas sees the cache and its own prefix).
    """
    import torch

    heads_q, heads_kv, d = q.shape[1], k.shape[1], q.shape[2]
    out = []
    for b in range(B):
        qb = q[b * canvas : (b + 1) * canvas].float().transpose(0, 1)
        kb = (
            k[b * S : (b + 1) * S]
            .float()
            .transpose(0, 1)
            .repeat_interleave(heads_q // heads_kv, 0)
        )
        vb = (
            v[b * S : (b + 1) * S]
            .float()
            .transpose(0, 1)
            .repeat_interleave(heads_q // heads_kv, 0)
        )
        scores = qb @ kb.transpose(1, 2) * d**-0.5
        if causal:
            i = torch.arange(canvas, device=q.device)[:, None]
            j = torch.arange(S, device=q.device)[None, :]
            scores = scores.masked_fill(j > S - canvas + i, float("-inf"))
        out.append((scores.softmax(-1) @ vb).transpose(0, 1))
    return torch.cat(out)


def test_attn512() -> dict:
    """The paired-CTA head-dimension-512 kernel (plugin attn512) on a paged KV cache: largest
    absolute error against an FP32 reference, bidirectional and causal, for the engine's
    configurations (exchange mode 9; 80-token pages with one stage, 64-token tiles with two).
    """
    import torch

    from roofscope.plugins.attn512.pair import attn512_pair

    torch.manual_seed(0)
    heads_q, heads_kv, d, canvas, B, C = 16, 2, 512, 256, 3, 700
    S = C + canvas
    q = torch.randn(B * canvas, heads_q, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B * S, heads_kv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B * S, heads_kv, d, device="cuda", dtype=torch.bfloat16)
    cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32) * canvas
    seq_k = torch.full((B,), S, device="cuda", dtype=torch.int32)
    rows = []
    for causal in (False, True):
        ref = _canvas_reference(q, k, v, B, S, canvas, causal)
        flags = torch.full((B,), int(causal), device="cuda", dtype=torch.int32)
        for page, tile_n, stages in ((80, 80, 1), (64, 64, 2)):
            kc, vc, table = _paged(k, v, B, S, page)
            out = attn512_pair(
                q,
                kc,
                vc,
                cu_q,
                canvas,
                seqused_k=seq_k,
                page_table=table,
                dynamic_causal=flags,
                causal=True,
                xmode=9,
                tile_n=tile_n,
                num_stages=stages,
            ).float()
            rows.append(
                {
                    "causal": causal,
                    "page": page,
                    "tile_n": tile_n,
                    "stages": stages,
                    "max_abs_err": float((out - ref).abs().max()),
                    "ref_max_abs": float(ref.abs().max()),
                }
            )
    return {"rows": rows, "ok": all(r["max_abs_err"] < 2e-2 for r in rows)}


def test_moe_ws() -> dict:
    """The two-kernel FP8 experts (plugin moe_ws) at DiffusionGemma's shapes against an FP32
    reference on the same (padded, interleaved) weights, for the three tile plans.
    """
    import torch

    from roofscope.plugins.moe_ws import install, kernel

    torch.manual_seed(0)
    install._PLANS = install._plans()
    E, d, fe, k = 128, 2816, 704, 8
    rows = []
    for tokens in (
        16,
        256,
        2048,
    ):  # one call per plan: A = N k <= 512, <= 4096, above
        w1 = (torch.randn(E, 2 * fe, d, device="cuda") * 0.05).to(
            torch.float8_e4m3fn
        )
        w2 = (torch.randn(E, d, fe, device="cuda") * 0.05).to(
            torch.float8_e4m3fn
        )
        install._transform(w1, w2)
        s1 = torch.rand(E, device="cuda") + 0.5
        s2 = torch.rand(E, device="cuda") + 0.5
        x = torch.randn(tokens, d, device="cuda", dtype=torch.bfloat16)
        xq, xs = kernel.quant_rows(x)
        ids = torch.stack(
            [torch.randperm(E, device="cuda")[:k] for _ in range(tokens)]
        ).to(torch.int32)
        weights = torch.softmax(torch.randn(tokens, k, device="cuda"), -1)
        out = torch.empty(tokens, d, device="cuda", dtype=torch.bfloat16)
        kernel.moe(
            xq,
            weights,
            ids,
            w1,
            w2,
            s1,
            s2,
            install._plan_for(tokens * k),
            install._align,
            0,
            xq=(xq, xs),
            out=out,
        )
        ref = install._reference(xq, xs, ids, weights, w1, w2, s1, s2, 0)
        n = ref.shape[0]
        rows.append(
            {
                "tokens": tokens,
                "rel_err": float((out[:n].float() - ref).norm() / ref.norm()),
            }
        )
    return {"rows": rows, "ok": all(r["rel_err"] < 0.05 for r in rows)}


def main() -> None:
    """CLI entry point: run a named plugin self-test and print RESULT."""
    what = sys.argv[1]
    if what == "sampler":
        r = test_sampler()
    elif what == "window":
        r = test_window(len(sys.argv) > 2 and sys.argv[2] == "patched")
    elif what == "hd512":
        r = test_hd512()
    elif what == "attn512":
        r = test_attn512()
    elif what == "moe_ws":
        r = test_moe_ws()
    elif what == "window_fa3":
        r = window_fa3()
    elif what == "hd512_stages":
        r = hd512_stages()
    elif what == "attn_one":
        d, hkv, B, C = (int(x) for x in sys.argv[2].split(","))
        r = attn_one(d, hkv, B, C)
    else:
        raise SystemExit(f"unknown test {what}")
    print("RESULT " + json.dumps(r, default=str), flush=True)


if __name__ == "__main__":
    main()
