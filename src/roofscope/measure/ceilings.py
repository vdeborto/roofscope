"""Empirical ceilings: the highest rates this GPU sustains, measured.

The datasheet gives peak rates at the boost clock. A kernel can at best reach the **empirical
ceiling**: the highest rate a large, well-tuned kernel sustains on this GPU, at the clock the GPU
actually holds under load (the H200 is capped at 700 W). This module measures

    bandwidth  read (sum), copy and write over buffer sizes 0.25-8 GB;
    gemm       BF16 and FP8 over a sweep of shapes, FP8 with and without fast accumulation,
               random-normal and constant inputs (constant inputs draw less power);
    attention  FlashAttention 3 at head dimension 128, and FlashAttention 4 at 128/256/512 on the
               bidirectional canvas shape TD uses;
    shapes     the dense GEMMs at the exact shapes the engine runs, replayed in CUDA graphs with
               the weights cycled through more than the L2 cache (the "best available kernel at
               this shape" reference);
    burst      a 4 GB read and copy, and 20 back-to-back square GEMMs (BF16 and FP8): short runs
               at a higher clock, like the bursts in which the engine's kernels run;

and logs the SM clock and the power draw while each sustained measurement runs. Every sustained
rate is the median of runs of about 0.5 s each, after warm-up, so that it reflects the steady
clock and not a cold boost. `roofscope.core.hardware.ceilings_from_measurements` turns the output
into the ceilings of the report.

Two timing methods, both on the GPU's own clock (CUDA events, not Python's):

- `sustained`: back-to-back calls for about half a second, long enough for the clock to settle
  under the power cap;
- `graph_time`: the calls captured in one CUDA graph and replayed, for kernels of a few
  microseconds, which Python could not launch fast enough to keep the GPU busy.

Run in the GPU image: `python -m roofscope.measure.ceilings [bw|gemm|attn|shapes|burst|all]`; the
last line printed is `RESULT <json>`.

Book: Decoding at the Ridge, Measured inputs, Empirical ceilings:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/measured-inputs/#eff-ceilings
"""

from __future__ import annotations

import contextlib
import json
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from typing import Any


class Monitor:
    """Samples the SM clock (MHz) and the power draw (W) every 50 ms with nvidia-smi while active."""

    def __init__(self) -> None:
        self.samples: list[tuple[float, float]] = []
        self._process: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None

    def __enter__(self) -> Monitor:
        from roofscope.engine.gpu import _first_visible_gpu

        cmd = [
            "nvidia-smi",
            "--query-gpu=clocks.sm,power.draw",
            "--format=csv,noheader,nounits",
            "-lms",
            "50",
        ]
        gpu_id = _first_visible_gpu()
        if gpu_id is not None:
            cmd.extend(["-i", gpu_id])
        self._process = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        return self

    def _read(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            try:
                clock, power = (float(x) for x in line.split(","))
            except ValueError:  # a header or a partial line
                continue
            self.samples.append((clock, power))

    def __exit__(self, *exc: object) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.wait()
            if self._reader is not None:
                self._reader.join(timeout=5.0)
            if self._process.stdout is not None:
                self._process.stdout.close()

    def summary(self) -> dict[str, float | None]:
        """Median clock and power, without the first quarter of the samples (the ramp-up)."""
        s = self.samples[len(self.samples) // 4 :]
        if not s:
            return {"sm_mhz": None, "power_w": None}
        return {
            "sm_mhz": statistics.median(c for c, _ in s),
            "power_w": statistics.median(w for _, w in s),
        }


def sustained(
    fn: Callable[[], Any], seconds: float = 0.5, reps: int = 3
) -> float:
    """Median over `reps` of the mean time per call over about `seconds` of back-to-back calls."""
    import torch

    # Warm-up: the first calls pay for kernel selection and memory allocation.
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    # Two CUDA events are timestamps taken on the GPU when its stream reaches them, so the time
    # between `start` and `stop` is the GPU's, not the time Python takes to launch the calls.
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    # Time a single call, to choose how many calls fill about `seconds`.
    start.record()
    fn()
    stop.record()
    stop.synchronize()
    t_call = max(
        start.elapsed_time(stop) / 1e3, 1e-6
    )  # elapsed_time is in ms; t_call in s
    n_calls = min(4000, max(3, int(seconds / t_call)))
    t_per_call = []
    for _ in range(reps):
        # n_calls back-to-back calls: long enough for the clock to settle under the power cap.
        start.record()
        for _ in range(n_calls):
            fn()
        stop.record()
        stop.synchronize()
        t_per_call.append(start.elapsed_time(stop) / 1e3 / n_calls)
    return statistics.median(t_per_call)


def graph_time(calls: list[Callable[[], Any]], reps: int = 5) -> float:
    """Mean GPU time per call when `calls` are captured in one CUDA graph and replayed, so that the
    time is the GPU's and not Python's launch rate (small GEMMs take a few microseconds; launching
    them one by one from Python takes 15-30 us each).
    """
    import torch

    for f in calls[:3]:
        f()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()  # capture needs a warm-up on a side stream
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for f in calls[:2]:
            f()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for f in calls:
            f()
    graph.replay()
    torch.cuda.synchronize()
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    t_per_call = []
    for _ in range(reps):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        t_per_call.append(start.elapsed_time(stop) / 1e3 / len(calls))
    return statistics.median(t_per_call)


def best_mean_time(fn: Callable[[], Any], iters: int, warm: int = 5) -> float:
    """Best over three blocks of the mean time per call of `iters` back-to-back calls (bursts)."""
    import torch

    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    best = float("inf")
    for _ in range(3):
        start.record()
        for _ in range(iters):
            fn()
        stop.record()
        stop.synchronize()
        best = min(best, start.elapsed_time(stop) / 1e3 / iters)
    return best


def measure(fn: Callable[[], Any], seconds: float = 0.5) -> dict[str, Any]:
    """Time `fn` with `sustained` while nvidia-smi samples the SM clock and the power draw."""
    with Monitor() as monitor:
        t = sustained(fn, seconds)
    # t: seconds per call; sm_mhz and power_w: medians of the samples taken during the runs.
    return {"t": t, **monitor.summary()}


def _emit(row: dict[str, Any]) -> dict[str, Any]:
    """Print one result as a JSON line (progress in the container's log) and return it."""
    print(json.dumps(row), flush=True)
    return row


# ----------------------------------------------------------------------------- bandwidth


def bandwidth(
    sizes_gb: tuple[float, ...] = (0.25, 1, 4, 8),
) -> list[dict[str, Any]]:
    """Read, copy and write bandwidth of BF16 buffers of each size; a copy moves twice the bytes."""
    import torch

    rows = []
    for gb in sizes_gb:
        n = int(gb * 2**30) // 2
        x = torch.empty(n, dtype=torch.bfloat16, device="cuda").normal_()
        y = torch.empty_like(x)
        kinds: list[tuple[str, Callable[[], Any], int]] = [
            ("read", partial(torch.sum, x, dtype=torch.float32), 2 * n),
            ("copy", partial(y.copy_, x), 4 * n),
            ("write", partial(y.fill_, 1.0), 2 * n),
        ]
        for kind, fn, nbytes in kinds:
            r = measure(fn, 0.4)
            rows.append(
                _emit(
                    {
                        "kind": kind,
                        "GB": gb,
                        "TBps": nbytes / r["t"] / 1e12,
                        "sm_mhz": r["sm_mhz"],
                        "power_w": r["power_w"],
                    }
                )
            )
        del x, y
        torch.cuda.empty_cache()
    return rows


# ----------------------------------------------------------------------------- GEMM

GEMM_SHAPES = [(n, n, n) for n in (2048, 4096, 6144, 8192, 12288, 16384)] + [
    (16384, 8192, 8192),
    (8192, 16384, 8192),
    (8192, 8192, 16384),
    (32768, 4096, 4096),
    (4096, 4096, 32768),
]


def _matrix(rows: int, cols: int, data: str, dtype: Any) -> Any:
    """A random-normal or constant (0.5) matrix; constant inputs draw less power."""
    import torch

    t = (
        torch.randn(rows, cols, device="cuda")
        if data == "normal"
        else torch.full((rows, cols), 0.5, device="cuda")
    )
    return t.to(dtype)


def _scaled_mm(a: Any, b_t: Any, one: Any, fast: bool) -> Any:
    import torch

    return torch._scaled_mm(
        a,
        b_t,
        scale_a=one,
        scale_b=one,
        out_dtype=torch.bfloat16,
        use_fast_accum=fast,
    )


def gemm_sweep() -> list[dict[str, Any]]:
    """BF16 and FP8 GEMM rates over `GEMM_SHAPES`, on random and constant data."""
    import torch

    rows = []
    one = torch.ones((), device="cuda", dtype=torch.float32)
    for M, N, K in GEMM_SHAPES:
        flops = 2 * M * N * K
        for data in ("normal", "const"):
            a, b = (
                _matrix(M, K, data, torch.bfloat16),
                _matrix(N, K, data, torch.bfloat16),
            )
            r = measure(partial(torch.matmul, a, b.t()))
            rows.append(
                _emit(
                    {
                        "dtype": "bf16",
                        "M": M,
                        "N": N,
                        "K": K,
                        "data": data,
                        "TFLOPs": flops / r["t"] / 1e12,
                        "sm_mhz": r["sm_mhz"],
                        "power_w": r["power_w"],
                    }
                )
            )
            a8, b8 = (
                _matrix(M, K, data, torch.float8_e4m3fn),
                _matrix(N, K, data, torch.float8_e4m3fn),
            )
            for fast in (False, True):
                base = {
                    "dtype": "fp8",
                    "fast_accum": fast,
                    "M": M,
                    "N": N,
                    "K": K,
                    "data": data,
                }
                try:
                    r = measure(partial(_scaled_mm, a8, b8.t(), one, fast))
                    rows.append(
                        _emit(
                            {
                                **base,
                                "TFLOPs": flops / r["t"] / 1e12,
                                "sm_mhz": r["sm_mhz"],
                                "power_w": r["power_w"],
                            }
                        )
                    )
                except RuntimeError as e:  # no FP8 tensor cores
                    rows.append(_emit({**base, "error": str(e)[:200]}))
            del a, b, a8, b8
            torch.cuda.empty_cache()
    return rows


# ----------------------------------------------------------------------------- attention


def attention() -> list[dict[str, Any]]:
    """Long-context bidirectional attention: FA3 on Hopper, FA4 on Blackwell, FA2 on Ampere."""
    import torch

    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
    except ImportError as e:
        return [{"error": f"import: {e}"}]
    try:
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
    except ImportError:
        _flash_attn_fwd = None

    torch.manual_seed(0)
    rows = []
    major = torch.cuda.get_device_capability()[0]
    hopper = major == 9
    # Square long sequences, head dimension 128, 16 heads, non-causal:
    # FA2 on Ampere (SM80), FA3 on Hopper (SM90), FA4 on Blackwell (SM100+).
    for B, S in ((4, 8192), (2, 16384)):
        H, d = 16, 128
        q = torch.randn(B * S, H, d, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        cu = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * S
        if major < 9:
            kernel = "fa2"
            fn = partial(
                flash_attn_varlen_func,
                q,
                k,
                v,
                max_seqlen_q=S,
                cu_seqlens_q=cu,
                max_seqlen_k=S,
                cu_seqlens_k=cu,
                softmax_scale=d**-0.5,
                causal=False,
                fa_version=2,
            )
        elif hopper:
            kernel = "fa3"
            fn = partial(
                flash_attn_varlen_func,
                q,
                k,
                v,
                max_seqlen_q=S,
                cu_seqlens_q=cu,
                max_seqlen_k=S,
                cu_seqlens_k=cu,
                softmax_scale=d**-0.5,
                causal=False,
                fa_version=3,
            )
        elif _flash_attn_fwd is not None:
            kernel = "fa4"
            fn = partial(
                _flash_attn_fwd,
                q,
                k,
                v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=S,
                max_seqlen_k=S,
                softmax_scale=d**-0.5,
                causal=False,
            )
        else:
            rows.append(
                _emit(
                    {
                        "kernel": "fa4",
                        "d": d,
                        "B": B,
                        "Sq": S,
                        "error": "FA4 unavailable",
                    }
                )
            )
            continue
        try:
            r = measure(fn)
            rows.append(
                _emit(
                    {
                        "kernel": kernel,
                        "d": d,
                        "B": B,
                        "Sq": S,
                        "Sk": S,
                        "TFLOPs": 4 * B * H * S * S * d / r["t"] / 1e12,
                        "sm_mhz": r["sm_mhz"],
                        "power_w": r["power_w"],
                    }
                )
            )
        except Exception as e:
            rows.append(
                _emit(
                    {
                        "kernel": kernel,
                        "d": d,
                        "B": B,
                        "Sq": S,
                        "error": f"{type(e).__name__}: {str(e)[:300]}",
                    }
                )
            )
    if _flash_attn_fwd is None or major < 9:
        return rows
    # FA4 on TD's canvas shape: 256 queries attend to C + 256 keys, bidirectional.
    for d, heads_kv in ((128, 8), (256, 8), (512, 2)):
        for B, C in ((8, 16384), (32, 16384), (8, 65536)):
            heads_q, canvas, S = 16, 256, C + 256
            q = torch.randn(
                B * canvas, heads_q, d, device="cuda", dtype=torch.bfloat16
            )
            k = torch.randn(
                B * S, heads_kv, d, device="cuda", dtype=torch.bfloat16
            )
            v = torch.randn_like(k)
            cq = (
                torch.arange(0, B + 1, device="cuda", dtype=torch.int32)
                * canvas
            )
            ck = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * S
            # every canvas query sees all C + 256 keys. On Hopper this goes through the
            # `dynamic_causal` path that TD's attention uses (a per-request flag, here 0 =
            # bidirectional); that path exists only on SM90, elsewhere plain non-causal is the same
            # computation
            if hopper:
                bidirectional = torch.zeros(B, device="cuda", dtype=torch.int32)
                mask = {"causal": True, "dynamic_causal": bidirectional}
            else:
                mask = {"causal": False}
            fa4 = partial(
                _flash_attn_fwd,
                q,
                k,
                v,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=canvas,
                max_seqlen_k=S,
                softmax_scale=d**-0.5,
                **mask,
            )
            try:
                r = measure(fa4)
                rows.append(
                    _emit(
                        {
                            "kernel": "fa4",
                            "d": d,
                            "B": B,
                            "Sq": canvas,
                            "Sk": S,
                            "TFLOPs": 4
                            * B
                            * heads_q
                            * canvas
                            * S
                            * d
                            / r["t"]
                            / 1e12,
                            "sm_mhz": r["sm_mhz"],
                            "power_w": r["power_w"],
                        }
                    )
                )
            except Exception as e:  # a kernel this GPU lacks: AssertionError, NotImplementedError, ...
                rows.append(
                    _emit(
                        {
                            "kernel": "fa4",
                            "d": d,
                            "B": B,
                            "C": C,
                            "error": f"{type(e).__name__}: {str(e)[:300]}",
                        }
                    )
                )
            del q, k, v
            torch.cuda.empty_cache()
    return rows


# ----------------------------------------------------------------------------- burst


def burst(n: int = 8192) -> dict[str, Any]:
    """Short measurements: HBM read and copy of a 4 GiB buffer (10 calls), and 20 back-to-back
    square GEMMs of size n in BF16 and FP8 (per-tensor scales, BF16 output).
    """
    import torch

    numel = 4 * 2**30 // 2
    x = torch.empty(numel, dtype=torch.bfloat16, device="cuda").normal_()
    y = torch.empty_like(x)
    t_read = best_mean_time(
        partial(torch.sum, x, dtype=torch.float32), iters=10
    )
    t_copy = best_mean_time(partial(y.copy_, x), iters=10)
    out: dict[str, Any] = {
        "hbm": {"read_Bps": 2 * numel / t_read, "copy_Bps": 4 * numel / t_copy}
    }
    del x, y
    a = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    out["gemm_peak_bf16"] = {
        "n": n,
        "flops": 2
        * n**3
        / best_mean_time(partial(torch.matmul, a, b), iters=20),
    }
    try:
        a8 = torch.randn(n, n, device="cuda").to(torch.float8_e4m3fn)
        b8 = (
            torch.randn(n, n, device="cuda").to(torch.float8_e4m3fn).t()
        )  # column-major operand
        one = torch.ones((), device="cuda", dtype=torch.float32)
        t8 = best_mean_time(partial(_scaled_mm, a8, b8, one, False), iters=20)
        out["gemm_peak_fp8"] = {"n": n, "flops": 2 * n**3 / t8}
    except RuntimeError as e:  # no FP8 tensor cores (A100)
        out["gemm_peak_fp8"] = {"error": f"{type(e).__name__}: {e}"}
    return out


# ----------------------------------------------------------------------------- dense GEMMs at the engine's shapes

D = 2816
#: Gemma 4 26B-A4B's dense GEMMs (the book's model); other models pass their own shapes.
DENSE = {  # name: (K, N) of the weight; M = tokens
    "qkv_sliding": (D, (16 + 8 + 8) * 256),
    "o_sliding": (16 * 256, D),
    "qkv_global": (D, 16 * 512 + 2 * 512),
    "o_global": (16 * 512, D),
    "mlp_gate_up": (D, 2 * 2112),
    "mlp_down": (2112, D),
    "head": (D, 262144),
}
L2_CYCLES = 4  # the weights cycle through four times the GPU's L2, so that each call reads HBM


def shape_refs(
    tokens: tuple[int, ...] = (1, 8, 32, 64, 256, 2048, 8192, 16384),
    shapes: dict[str, tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Time the dense FP8 GEMMs at the engine's shapes, `shapes` = {name: (K, N)} (default: `DENSE`):
    cuBLAS with fast accumulation, and the CUTLASS kernel vLLM calls, with the weights cycled so that
    they come from HBM and not from L2.
    """
    import torch

    try:
        from vllm import _custom_ops as ops
    except ImportError:
        ops = None
    rows = []
    for name, (K, N) in (shapes or DENSE).items():
        for M in tokens:
            if name == "head" and M > 4096:
                continue
            is_bf16 = name == "head"  # lm_head runs in BF16, not FP8
            l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
            weight_bytes = (2 if is_bf16 else 1) * N * K
            copies = max(2, -(-L2_CYCLES * l2_bytes // weight_bytes))
            F = 2 * M * N * K
            Q = weight_bytes + (2 if is_bf16 else 1) * M * K + 2 * M * N
            res: dict[str, Any] = {
                "name": name,
                "M": M,
                "N": N,
                "K": K,
                "F": F,
                "Q": Q,
            }
            n_calls = max(
                copies, min(200, int(2e-3 / max(Q / 4e12, 1e-6)) + copies)
            )
            if is_bf16:
                weights = [
                    torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
                    for _ in range(copies)
                ]
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                cycled = [weights[i % copies].t() for i in range(n_calls)]
                calls: dict[str, list[Callable[[], Any]]] = {
                    "cublas_bf16": [partial(torch.matmul, x, w) for w in cycled]
                }
            else:
                weights = [
                    torch.randn(N, K, device="cuda").to(torch.float8_e4m3fn)
                    for _ in range(copies)
                ]
                x = torch.randn(M, K, device="cuda").to(torch.float8_e4m3fn)
                scale_x = torch.ones(M, 1, device="cuda", dtype=torch.float32)
                one = torch.ones((), device="cuda", dtype=torch.float32)
                cycled = [weights[i % copies].t() for i in range(n_calls)]
                calls = {
                    "cublas_fp8_fast": [
                        partial(_scaled_mm, x, w, one, True) for w in cycled
                    ]
                }
                if ops is not None and hasattr(ops, "cutlass_scaled_mm"):
                    calls["cutlass_vllm"] = [
                        partial(
                            ops.cutlass_scaled_mm,
                            x,
                            w,
                            scale_x,
                            one.view(1, 1),
                            torch.bfloat16,
                        )
                        for w in cycled
                    ]
            for kernel, kernel_calls in calls.items():
                try:
                    t = graph_time(kernel_calls)
                    res[kernel] = {
                        "t": t,
                        "TFLOPs": F / t / 1e12,
                        "TBps": Q / t / 1e12,
                    }
                except RuntimeError as e:
                    res[kernel] = {"error": str(e)[:200]}
            rows.append(_emit(res))
            del weights, x
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    """Run requested GPU ceiling measurements and print RESULT <json>."""
    import torch

    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out: dict[str, Any] = {"gpu": torch.cuda.get_device_name()}
    t0 = time.time()
    sections: dict[str, Callable[[], Any]] = {
        "bw": bandwidth,
        "gemm": gemm_sweep,
        "attn": attention,
        "shapes": shape_refs,
        "burst": burst,
    }
    names = {
        "bw": "bandwidth",
        "gemm": "gemm",
        "attn": "attention",
        "shapes": "shapes",
        "burst": "burst",
    }
    for key, section in sections.items():
        if which not in ("all", key):
            continue
        try:  # one failing section (a kernel this GPU lacks) must not lose the others
            out[names[key]] = section()
        except Exception as e:
            out[f"{names[key]}_error"] = f"{type(e).__name__}: {str(e)[:500]}"
            with contextlib.suppress(Exception):
                torch.cuda.synchronize()
    out["seconds"] = time.time() - t0
    print("RESULT " + json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    main()
