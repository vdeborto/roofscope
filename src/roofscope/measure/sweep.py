"""Unified burst-and-sustained GPU ceiling sweep.

Every benchmark case runs twice through the exact same CUDA graph over `R`
rotating input copies (> 4 x L2 cache) so that burst vs. sustained isolates
GPU state (rested at boost clock vs. power-capped at 700 W) from launch
overhead, kernel selection, input distribution, and cache residency.

Pure-Python planning and analysis helpers (case generation, L2 copy counts,
`n`-call selection, NVML tail aggregation, pilot trace analysis) live at top
level with lazy GPU imports so CPU tests run without PyTorch or CUDA.

Run in a GPU image:
    python -m roofscope.measure.sweep pilot
    python -m roofscope.measure.sweep run [--spread] [--out /results/sweep/h200.jsonl]
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import random
import statistics
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from roofscope.core import costmodel as cm
from roofscope.measure.ceilings import GEMM_SHAPES

PROTOCOL_VERSION = "burst_sustained_v1"

#: STREAM factor: rotating input pool exceeds 4 x L2 cache capacity.
L2_MULTIPLIER = 4
#: Hopper GH100/H200 L2 cache size (bytes), used when planning offline.
DEFAULT_L2_BYTES = 50_000_000
#: Target duration of one CUDA-graph replay (seconds).
TARGET_WINDOW_S = 5e-3
#: Cases with `t_w > 10 ms` may throttle inside one window and stay out of ceilings.
LONG_WINDOW_S = 10e-3
#: Above 1 ms, ~20 us Python launch latency is < 2%, so the trial graph is skipped.
EAGER_SKIP_TRIAL_S = 1e-3
#: Steady-state NVML aggregation window `[t_end - TAIL_S, t_end]` (seconds).
TAIL_S = 0.200
#: NVML background polling period (seconds).
NVML_INTERVAL_S = 0.005
#: Timed windows per mode (burst and sustained).
N_WINDOWS = 5
#: Upper bound on nodes captured in one CUDA graph for very short kernels.
MAX_GRAPH_CALLS = 2000
#: Thermal warm-up duration before case 0 (seconds).
THERMAL_WARMUP_S = 30.0
#: Idle cooldown after the 30 s thermal warm-up so case 1 starts rested (seconds).
THERMAL_COOLDOWN_S = 10.0
#: Minimum fraction of expected NVML samples in the tail window before flagging.
NVML_MIN_SAMPLE_FRAC = 0.5
#: Burst-pair inter-replay gaps (ms) tested by the pilot.
PILOT_PAIR_GAPS_MS: tuple[int, ...] = (0, 25, 50, 100, 200, 500, 1000)
#: Repeats per gap in the pilot burst-pair sweep (median decides each gap).
PILOT_PAIR_REPEATS = 3
#: Direct 5 ms burst probe gaps (ms) after the 2 s load for `g_sustained`.
PILOT_SUSTAINED_PROBES_MS: tuple[int, ...] = (
    250,
    500,
    1000,
    1500,
    2000,
    3000,
)
#: Repeats per probe gap in the sustained-recovery probes (the median decides each gap).
PILOT_PROBE_REPEATS = 3
#: Idle rest before each 2 s probe load and before each rested burst, so that every load
#: and every rested burst start from a near-rested GPU (seconds).
PILOT_PROBE_REST_S = 5.0

#: Token counts M of the swept GEMMs: AR decode batches and TD canvas batches.
AR_TOKENS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
TD_TOKENS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384)
ALL_TOKENS: tuple[int, ...] = AR_TOKENS + TD_TOKENS
HEAD_TOKENS: tuple[int, ...] = (*AR_TOKENS, 256, 512, 1024, 2048, 4096)
EXPERT_TOKENS: tuple[int, ...] = (1, 8, 32, 128, 512)
ATTN_CONTEXTS: tuple[int, ...] = (1024, 4096, 16384, 65536)
ATTN_TD_BATCHES: tuple[int, ...] = (1, 8, 32)
ATTN_AR_BATCHES: tuple[int, ...] = (1, 8, 32, 64)
MEMORY_SIZES_GB: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

#: PagedAttention KV block size used for AR decode cases.
PAGED_BLOCK_SIZE = 16


# ----------------------------------------------------------------------------- data types


@dataclass(frozen=True)
class SweepParams:
    """Timing parameters for `run_sweep`, calibrated by the pilot."""

    g_burst: float = 0.200
    g_sustained: float = 1.500
    lead_in: float = 0.400
    tail_s: float = TAIL_S
    pre_roll_gb: float = 0.0  # > 0 enables short copy wake-up before bursts
    thermal_warmup_s: float = THERMAL_WARMUP_S
    thermal_cooldown_s: float = THERMAL_COOLDOWN_S
    seed: int = 0
    hbm_budget_frac: float = 0.60


@dataclass(frozen=True)
class SweepCase:
    """One isolated kernel case to measure in both burst and sustained modes."""

    case_id: str
    group: str
    kind: str  # "gemm" | "attention" | "memory"
    kernel: str
    dtype: str  # "bf16" | "fp8"
    data: str  # "normal" | "const"
    flops: int
    bytes_total: int
    read_bytes: int
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NVMLSample:
    """One NVML telemetry reading timestamped with `time.monotonic()`."""

    t: float
    sm_mhz: float | None
    power_avg_w: float | None
    power_instant_w: float | None
    temp_c: float | None


# ----------------------------------------------------------------------------- pure planning helpers


def copies_for_l2(
    read_bytes: int,
    l2_bytes: int = DEFAULT_L2_BYTES,
    *,
    max_bytes: int | None = None,
) -> tuple[int, bool]:
    """Smallest `R >= 1` such that `R * read_bytes > 4 * l2_bytes`.

    Returns `(R, r_short_of_l2)` where `r_short_of_l2` is True when `max_bytes`
    forced `R` below the `4 * l2_bytes` threshold.
    """
    if read_bytes <= 0:
        return 1, False
    target = L2_MULTIPLIER * l2_bytes
    needed = max(1, (target // read_bytes) + 1)
    if max_bytes is None:
        return needed, False
    max_copies = max(1, max_bytes // read_bytes)
    if needed > max_copies:
        return max_copies, True
    return needed, False


def choose_n_calls(
    t_eager_s: float,
    r_copies: int,
    *,
    t_trial_s: float | None = None,
    target_s: float = TARGET_WINDOW_S,
) -> tuple[int, bool]:
    """Choose the number of calls `n` in one CUDA graph.

    - If `t_eager_s > 1 ms`: `n = max(1, round(target_s / t_eager_s))` (so
      `n = 1` automatically whenever `t_eager_s > 5 ms`), flagging `R > n`.
    - Otherwise (`t_eager_s <= 1 ms`): use `t_trial_s` from the trial graph and
      set `n = min(MAX_GRAPH_CALLS, max(r_copies, round(target_s / t_trial_s)))`.
    """
    if t_eager_s > EAGER_SKIP_TRIAL_S:
        n = max(1, round(target_s / t_eager_s))
        return n, r_copies > n
    t_ref = t_trial_s if t_trial_s is not None else t_eager_s
    t_ref = max(t_ref, 1e-9)
    n = min(MAX_GRAPH_CALLS, max(r_copies, max(1, round(target_s / t_ref))))
    return n, r_copies > n


def _gemm_case(
    group: str,
    name: str,
    M: int,
    N: int,
    K: int,
    kernel: str,
    data: str = "normal",
) -> SweepCase:
    is_bf16 = kernel == "cublas_bf16"
    dtype = "bf16" if is_bf16 else "fp8"
    in_b = 2 if is_bf16 else 1
    weight_bytes = in_b * N * K
    act_bytes = in_b * M * K
    out_bytes = 2 * M * N  # BF16 output
    return SweepCase(
        case_id=f"{group}:{name}:M{M}_N{N}_K{K}:{kernel}:{data}",
        group=group,
        kind="gemm",
        kernel=kernel,
        dtype=dtype,
        data=data,
        flops=2 * M * N * K,
        bytes_total=weight_bytes + act_bytes + out_bytes,
        read_bytes=weight_bytes,
        params={"name": name, "M": M, "N": N, "K": K},
    )


def generate_cases(
    model: cm.Model | None = None,
    *,
    seed: int = 0,
    shuffle: bool = True,
    vllm_qkv_global_dup: bool = True,
) -> list[SweepCase]:
    """Generate the 378 cases of the sweep.

    `vllm_qkv_global_dup=True` matches vLLM 0.28.0's instantiated Gemma 4
    `QKVParallelLinear` where `k_proj` is duplicated into `v_proj` at load time
    (`qkv_global` width 10,240 rather than 9,216).
    """
    m = model or cm.gemma4_26b()
    sliding = next(layer for layer in m.layers if layer.attn == "sliding")
    glob = next(layer for layer in m.layers if layer.attn == "global")
    qkv_global_out = (
        (glob.nq + 2 * glob.nkv) * glob.h
        if vllm_qkv_global_dup
        else (glob.nq + glob.nkv) * glob.h
    )

    cases: list[SweepCase] = []

    # 1. Dense projections: 6 shapes x (14 x 2 + 7) = 210
    dense_shapes: dict[str, tuple[int, int]] = {
        "qkv_sliding": (m.d, (sliding.nq + 2 * sliding.nkv) * sliding.h),
        "o_sliding": (sliding.nq * sliding.h, m.d),
        "qkv_global": (m.d, qkv_global_out),
        "o_global": (glob.nq * glob.h, m.d),
        "mlp_gate_up": (m.d, 2 * m.fD),
        "mlp_down": (m.fD, m.d),
    }
    for name, (K, N) in dense_shapes.items():
        for M in ALL_TOKENS:
            kernels = ["cublas_fp8_fast", "cutlass_fp8"]
            if M > 64:
                kernels.append("cublas_fp8")
            for kernel in kernels:
                cases.append(_gemm_case("dense", name, M, N, K, kernel))

    # 2. Vocabulary head: 12 cases (BF16)
    for M in HEAD_TOKENS:
        cases.append(_gemm_case("head", "head", M, m.V, m.d, "cublas_bf16"))

    # 3. Self-conditioning soft embedding (TD): 7 cases (BF16)
    for M in TD_TOKENS:
        cases.append(
            _gemm_case("soft_emb", "soft_emb", M, m.d, m.V, "cublas_bf16")
        )

    # 4. Expert GEMMs as dense GEMMs: 2 x (5 x 2 + 2) = 24
    expert_shapes = {
        "expert_gate_up": (m.d, 2 * m.fE),
        "expert_down": (m.fE, m.d),
    }
    for name, (K, N) in expert_shapes.items():
        for M in EXPERT_TOKENS:
            kernels = ["cublas_fp8_fast", "cutlass_fp8"]
            if M >= 128:
                kernels.append("cublas_fp8")
            for kernel in kernels:
                cases.append(_gemm_case("expert", name, M, N, K, kernel))

    # 5. Generic reference shapes: 11 x 7 = 77
    for M, N, K in GEMM_SHAPES:
        name = f"{M}x{N}x{K}"
        for kernel in (
            "cublas_bf16",
            "cublas_fp8",
            "cublas_fp8_fast",
            "cutlass_fp8",
        ):
            cases.append(_gemm_case("generic", name, M, N, K, kernel, "normal"))
        for kernel in ("cublas_bf16", "cublas_fp8", "cublas_fp8_fast"):
            cases.append(_gemm_case("generic", name, M, N, K, kernel, "const"))

    # 6. TD global attention (FA4, d=512, Sq=256, bidirectional): 4 x 3 = 12
    canvas = cm.Work.b
    opts = cm.Opts()
    for C in ATTN_CONTEXTS:
        for B in ATTN_TD_BATCHES:
            sk = C + canvas
            keys = int(cm.attended_keys(m, glob, C, canvas, "bidir", opts))
            flops = 4 * B * glob.nq * glob.h * keys
            kv_bytes = B * sk * 2 * glob.nkv * glob.h * 2  # K and V, BF16
            qo_bytes = 2 * B * canvas * glob.nq * glob.h * 2
            cases.append(
                SweepCase(
                    case_id=f"attn_td:fa4_global:B{B}_C{C}:bf16",
                    group="attn_td",
                    kind="attention",
                    kernel="fa4_td",
                    dtype="bf16",
                    data="normal",
                    flops=flops,
                    bytes_total=kv_bytes + qo_bytes,
                    read_bytes=kv_bytes,
                    params={
                        "B": B,
                        "C": C,
                        "Sq": canvas,
                        "Sk": sk,
                        "Hq": glob.nq,
                        "Hkv": glob.nkv,
                        "d": glob.h,
                    },
                )
            )

    # 7. AR global attention (paged decode, Sq=1, d=512): 4 x 4 = 16
    for C in ATTN_CONTEXTS:
        for B in ATTN_AR_BATCHES:
            sk = C + 1
            keys = int(cm.attended_keys(m, glob, C, 1, "causal", opts))
            flops = 4 * B * glob.nq * glob.h * keys
            kv_bytes = B * sk * 2 * glob.nkv * glob.h * 2
            qo_bytes = 2 * B * 1 * glob.nq * glob.h * 2
            cases.append(
                SweepCase(
                    case_id=f"attn_ar:fa4_paged_global:B{B}_C{C}:bf16",
                    group="attn_ar",
                    kind="attention",
                    kernel="fa4_ar_paged",
                    dtype="bf16",
                    data="normal",
                    flops=flops,
                    bytes_total=kv_bytes + qo_bytes,
                    read_bytes=kv_bytes,
                    params={
                        "B": B,
                        "C": C,
                        "Sq": 1,
                        "Sk": sk,
                        "Hq": glob.nq,
                        "Hkv": glob.nkv,
                        "d": glob.h,
                        "block_size": PAGED_BLOCK_SIZE,
                    },
                )
            )

    # 8. Attention reference (FA3, d=128, bidirectional): 2 cases
    for B, S in ((4, 8192), (2, 16384)):
        hq, hkv, d = 16, 16, 128
        flops = 4 * B * hq * S * S * d
        kv_bytes = B * S * 2 * hkv * d * 2
        qo_bytes = 2 * B * S * hq * d * 2
        cases.append(
            SweepCase(
                case_id=f"attn_ref:fa3_d128:B{B}_S{S}:bf16",
                group="attn_ref",
                kind="attention",
                kernel="fa3_ref",
                dtype="bf16",
                data="normal",
                flops=flops,
                bytes_total=kv_bytes + qo_bytes,
                read_bytes=kv_bytes,
                params={
                    "B": B,
                    "C": S,
                    "Sq": S,
                    "Sk": S,
                    "Hq": hq,
                    "Hkv": hkv,
                    "d": d,
                },
            )
        )

    # 9. Memory: 3 x 6 = 18
    for gb in MEMORY_SIZES_GB:
        numel = int(gb * 2**30) // 2
        buf_bytes = 2 * numel
        for kind, total in (
            ("read", buf_bytes),
            ("copy", 2 * buf_bytes),
            ("write", buf_bytes),
        ):
            gb_tag = f"{gb:g}GB"
            cases.append(
                SweepCase(
                    case_id=f"memory:{kind}:{gb_tag}:bf16",
                    group="memory",
                    kind="memory",
                    kernel=kind,
                    dtype="bf16",
                    data="normal",
                    flops=0,
                    bytes_total=total,
                    read_bytes=buf_bytes,
                    params={"gb": gb, "numel": numel},
                )
            )

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(cases)
    return cases


#: Fixed subset of 20 representative case IDs for the second-GPU spread control.
SPREAD_CASE_IDS: tuple[str, ...] = (
    # Generic GEMMs (BF16, FP8 slow/fast, CUTLASS, normal & const)
    "generic:8192x8192x8192:M8192_N8192_K8192:cublas_bf16:normal",
    "generic:8192x8192x8192:M8192_N8192_K8192:cublas_fp8_fast:normal",
    "generic:8192x8192x8192:M8192_N8192_K8192:cublas_fp8:normal",
    "generic:8192x8192x8192:M8192_N8192_K8192:cutlass_fp8:normal",
    "generic:8192x8192x8192:M8192_N8192_K8192:cublas_bf16:const",
    "generic:8192x8192x8192:M8192_N8192_K8192:cublas_fp8_fast:const",
    "generic:12288x12288x12288:M12288_N12288_K12288:cublas_fp8_fast:normal",
    # Model dense projections (compute-bound + memory-bound)
    "dense:o_sliding:M2048_N2816_K4096:cublas_fp8_fast:normal",
    "dense:o_sliding:M2048_N2816_K4096:cutlass_fp8:normal",
    "dense:qkv_global:M8192_N10240_K2816:cublas_fp8_fast:normal",
    "dense:mlp_gate_up:M1_N4224_K2816:cutlass_fp8:normal",
    "head:head:M2048_N262144_K2816:cublas_bf16:normal",
    "expert:expert_gate_up:M512_N1408_K2816:cublas_fp8_fast:normal",
    # Attention (FA3 ref, FA4 TD global, FA4 AR paged global)
    "attn_ref:fa3_d128:B2_S16384:bf16",
    "attn_ref:fa3_d128:B4_S8192:bf16",
    "attn_td:fa4_global:B8_C16384:bf16",
    "attn_ar:fa4_paged_global:B32_C16384:bf16",
    # Memory (read, copy, write)
    "memory:read:4GB:bf16",
    "memory:copy:4GB:bf16",
    "memory:write:4GB:bf16",
)


def spread_cases(cases: Sequence[SweepCase]) -> list[SweepCase]:
    """Select the 20-case GPU-to-GPU spread subset, preserving order."""
    wanted = set(SPREAD_CASE_IDS)
    return [c for c in cases if c.case_id in wanted]


# ----------------------------------------------------------------------------- NVML sampler


_NVML_CLOCK_SM = 1
_NVML_TEMPERATURE_GPU = 0
_NVML_FI_DEV_POWER_INSTANT = 186
_NVML_VALUE_TYPE_DOUBLE = 0
_NVML_VALUE_TYPE_UNSIGNED_INT = 1
_NVML_VALUE_TYPE_UNSIGNED_LONG = 2
_NVML_VALUE_TYPE_UNSIGNED_LONG_LONG = 3
_NVML_VALUE_TYPE_SIGNED_LONG_LONG = 4


class _NvmlValue(ctypes.Union):
    _fields_ = [
        ("dVal", ctypes.c_double),
        ("uiVal", ctypes.c_uint),
        ("ulVal", ctypes.c_ulong),
        ("ullVal", ctypes.c_ulonglong),
        ("sllVal", ctypes.c_longlong),
    ]


class _NvmlFieldValue(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint),
        ("scopeId", ctypes.c_uint),
        ("timestamp", ctypes.c_longlong),
        ("latencyUsec", ctypes.c_longlong),
        ("valueType", ctypes.c_uint),
        ("nvmlReturn", ctypes.c_uint),
        ("value", _NvmlValue),
    ]


class _NVMLDevice:
    """Thin NVML wrapper using ctypes on `libnvidia-ml.so.1` (zero pip deps)."""

    def __init__(self, device: int | str = 0) -> None:
        self._lib = ctypes.CDLL("libnvidia-ml.so.1")
        self._configure_abi()
        rc = self._lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed with code {rc}")
        self._handle = ctypes.c_void_p()
        if isinstance(device, str):
            rc = self._lib.nvmlDeviceGetHandleByUUID(
                device.encode("utf-8"), ctypes.byref(self._handle)
            )
            if rc != 0:
                raise RuntimeError(
                    f"nvmlDeviceGetHandleByUUID({device!r}) failed: {rc}"
                )
        else:
            rc = self._lib.nvmlDeviceGetHandleByIndex_v2(
                ctypes.c_uint(device), ctypes.byref(self._handle)
            )
            if rc != 0:
                raise RuntimeError(
                    f"nvmlDeviceGetHandleByIndex_v2({device}) failed: {rc}"
                )
        self._has_field_values = hasattr(self._lib, "nvmlDeviceGetFieldValues")

    def _configure_abi(self) -> None:
        c_uint_p = ctypes.POINTER(ctypes.c_uint)
        self._lib.nvmlInit_v2.argtypes = []
        self._lib.nvmlInit_v2.restype = ctypes.c_uint
        self._lib.nvmlShutdown.argtypes = []
        self._lib.nvmlShutdown.restype = ctypes.c_uint
        self._lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_uint
        if hasattr(self._lib, "nvmlDeviceGetHandleByUUID"):
            self._lib.nvmlDeviceGetHandleByUUID.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.nvmlDeviceGetHandleByUUID.restype = ctypes.c_uint
        self._lib.nvmlDeviceGetUUID.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        self._lib.nvmlDeviceGetUUID.restype = ctypes.c_uint
        self._lib.nvmlSystemGetDriverVersion.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        self._lib.nvmlSystemGetDriverVersion.restype = ctypes.c_uint
        self._lib.nvmlDeviceGetClockInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            c_uint_p,
        ]
        self._lib.nvmlDeviceGetClockInfo.restype = ctypes.c_uint
        self._lib.nvmlDeviceGetTemperature.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            c_uint_p,
        ]
        self._lib.nvmlDeviceGetTemperature.restype = ctypes.c_uint
        self._lib.nvmlDeviceGetPowerUsage.argtypes = [
            ctypes.c_void_p,
            c_uint_p,
        ]
        self._lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_uint
        if hasattr(self._lib, "nvmlDeviceGetFieldValues"):
            self._lib.nvmlDeviceGetFieldValues.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(_NvmlFieldValue),
            ]
            self._lib.nvmlDeviceGetFieldValues.restype = ctypes.c_uint

    def identity(self) -> dict[str, Any]:
        """Return GPU UUID, driver version, name, and idle clock/temp."""
        buf = ctypes.create_string_buffer(96)
        uuid = None
        if self._lib.nvmlDeviceGetUUID(self._handle, buf, len(buf)) == 0:
            uuid = buf.value.decode("utf-8", errors="replace")
        driver = None
        dbuf = ctypes.create_string_buffer(96)
        if self._lib.nvmlSystemGetDriverVersion(dbuf, len(dbuf)) == 0:
            driver = dbuf.value.decode("utf-8", errors="replace")
        sample = self.read()
        return {
            "uuid": uuid,
            "driver": driver,
            "idle_sm_mhz": sample.sm_mhz,
            "idle_power_avg_w": sample.power_avg_w,
            "idle_power_instant_w": sample.power_instant_w,
            "idle_temp_c": sample.temp_c,
        }

    def read(self) -> NVMLSample:
        """Read SM clock (MHz), average & instant power (W), and temperature (C)."""
        t = time.monotonic()
        val = ctypes.c_uint()
        sm_mhz = (
            float(val.value)
            if self._lib.nvmlDeviceGetClockInfo(
                self._handle, ctypes.c_uint(_NVML_CLOCK_SM), ctypes.byref(val)
            )
            == 0
            else None
        )
        temp_c = (
            float(val.value)
            if self._lib.nvmlDeviceGetTemperature(
                self._handle,
                ctypes.c_uint(_NVML_TEMPERATURE_GPU),
                ctypes.byref(val),
            )
            == 0
            else None
        )
        power_avg_w = (
            float(val.value) / 1000.0
            if self._lib.nvmlDeviceGetPowerUsage(
                self._handle, ctypes.byref(val)
            )
            == 0
            else None
        )
        power_instant_w = self._read_instant_power()
        return NVMLSample(
            t=t,
            sm_mhz=sm_mhz,
            power_avg_w=power_avg_w,
            power_instant_w=power_instant_w,
            temp_c=temp_c,
        )

    def _read_instant_power(self) -> float | None:
        if not self._has_field_values:
            return None
        fv = _NvmlFieldValue()
        fv.fieldId = _NVML_FI_DEV_POWER_INSTANT
        rc = self._lib.nvmlDeviceGetFieldValues(
            self._handle, ctypes.c_int(1), ctypes.byref(fv)
        )
        if rc != 0 or fv.nvmlReturn != 0:
            return None
        if fv.valueType == _NVML_VALUE_TYPE_UNSIGNED_INT:
            return float(fv.value.uiVal) / 1000.0
        if fv.valueType == _NVML_VALUE_TYPE_UNSIGNED_LONG:
            return float(fv.value.ulVal) / 1000.0
        if fv.valueType == _NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
            return float(fv.value.ullVal) / 1000.0
        if fv.valueType == _NVML_VALUE_TYPE_DOUBLE:
            return float(fv.value.dVal) / 1000.0
        return None

    def close(self) -> None:
        """Shut down the NVML handle."""
        with contextlib.suppress(Exception):
            self._lib.nvmlShutdown()


def _visible_nvml_device() -> int | str:
    """Return the NVML index or GPU UUID of the first visible CUDA device."""
    from roofscope.engine.gpu import _first_visible_gpu

    first = _first_visible_gpu()
    if first is None:
        return 0
    if first.isdigit():
        return int(first)
    if first.startswith(("GPU-", "MIG-")):
        return first
    return 0


class NVMLSampler:
    """Background thread polling NVML every `interval_s` (default 5 ms)."""

    def __init__(
        self,
        device: _NVMLDevice | None = None,
        interval_s: float = NVML_INTERVAL_S,
    ) -> None:
        self._device = device
        self._owns_device = device is None
        self.interval_s = interval_s
        self.samples: list[NVMLSample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> NVMLSampler:
        if self._device is None:
            self._device = _NVMLDevice(_visible_nvml_device())
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        assert self._device is not None
        next_t = time.monotonic()
        while not self._stop.is_set():
            self.samples.append(self._device.read())
            next_t += self.interval_s
            wait = next_t - time.monotonic()
            if wait > 0:
                self._stop.wait(wait)
            else:
                next_t = time.monotonic()

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._owns_device and self._device is not None:
            self._device.close()
            self._device = None


def summarize_tail(
    samples: Sequence[NVMLSample],
    t_end: float,
    tail_s: float = TAIL_S,
    *,
    interval_s: float = NVML_INTERVAL_S,
    prefer_instant: bool = True,
) -> dict[str, Any]:
    """Median SM clock, power, and temperature in `[t_end - tail_s, t_end]`.

    Never substitutes samples from outside the tail window; rows with fewer than
    half the expected samples (`tail_s / interval_s`) are flagged via
    `nvml_low_samples`.
    """
    t_start = t_end - tail_s
    in_tail = [s for s in samples if t_start <= s.t <= t_end]
    expected = max(1, round(tail_s / max(interval_s, 1e-6)))
    min_ok = max(1, math.ceil(expected * NVML_MIN_SAMPLE_FRAC))
    low_samples = len(in_tail) < min_ok
    clocks = [s.sm_mhz for s in in_tail if s.sm_mhz is not None]
    temps = [s.temp_c for s in in_tail if s.temp_c is not None]
    p_inst = [
        s.power_instant_w for s in in_tail if s.power_instant_w is not None
    ]
    p_avg = [s.power_avg_w for s in in_tail if s.power_avg_w is not None]
    if prefer_instant and p_inst:
        power_w: float | None = statistics.median(p_inst)
        power_src = "instant"
    elif p_avg:
        power_w = statistics.median(p_avg)
        power_src = "average"
    else:
        power_w = None
        power_src = "none"
    return {
        "sm_mhz": statistics.median(clocks) if clocks else None,
        "power_w": power_w,
        "power_avg_w": statistics.median(p_avg) if p_avg else None,
        "power_instant_w": statistics.median(p_inst) if p_inst else None,
        "power_source": power_src,
        "temp_c": statistics.median(temps) if temps else None,
        "n_nvml_samples": len(in_tail),
        "expected_nvml_samples": expected,
        "nvml_low_samples": low_samples,
    }


# ----------------------------------------------------------------------------- pilot analysis (pure Python)


def settling_time(
    times: Sequence[float],
    values: Sequence[float | None],
    *,
    rel_tol: float = 0.01,
) -> float | None:
    """Earliest time `t` after which all remaining samples stay within `rel_tol`
    of the final-quarter median.
    """
    pts = [(t, v) for t, v in zip(times, values, strict=True) if v is not None]
    if len(pts) < 4:
        return None
    tail = [v for _, v in pts[3 * len(pts) // 4 :]]
    target = statistics.median(tail)
    if target == 0:
        return 0.0
    t0 = pts[0][0]
    lo, hi = target * (1.0 - rel_tol), target * (1.0 + rel_tol)
    last_outside = -1
    for i, (_, v) in enumerate(pts):
        if not (lo <= v <= hi):
            last_outside = i
    if last_outside + 1 >= len(pts):
        return pts[-1][0] - t0
    return pts[last_outside + 1][0] - t0


def _monotone_passing_gap(
    gap_ratios: Sequence[tuple[int, float]],
    *,
    rel_tol: float = 0.01,
) -> tuple[int | None, bool, dict[int, float]]:
    """Return `(gap_ms, saturated, medians)` using a monotone suffix rule.

    Groups repeated `(gap_ms, ratio)` observations by `gap_ms`, takes the median
    ratio per gap, and returns the smallest gap such that its median AND the
    median of every larger tested gap satisfy `ratio <= 1.0 + rel_tol`.
    If the largest gap fails, returns `(max_gap, True, medians)`.
    """
    by_gap: dict[int, list[float]] = {}
    for gap_ms, ratio in gap_ratios:
        by_gap.setdefault(int(gap_ms), []).append(float(ratio))
    if not by_gap:
        return None, False, {}
    gaps = sorted(by_gap)
    medians = {g: statistics.median(by_gap[g]) for g in gaps}
    limit = 1.0 + rel_tol
    last_fail = -1
    for i, g in enumerate(gaps):
        if medians[g] > limit:
            last_fail = i
    if last_fail + 1 >= len(gaps):
        return gaps[-1], True, medians
    return gaps[last_fail + 1], False, medians


def analyze_pilot_case(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Extract settling time, ramp-up ratio, and recovery times from one pilot case."""
    t_load0 = float(trace["t_load_start"])
    t_load1 = float(trace["t_load_end"])
    samples = trace["nvml"]
    pre = [s for s in samples if s["t"] < t_load0]
    load = [s for s in samples if t_load0 <= s["t"] <= t_load1]
    post = [
        s for s in samples if t_load1 < s["t"] <= float(trace["t_post_end"])
    ]

    load_t = [s["t"] for s in load]
    clock_settle = settling_time(load_t, [s["sm_mhz"] for s in load])
    p_inst_settle = settling_time(load_t, [s["power_instant_w"] for s in load])
    p_avg_settle = settling_time(load_t, [s["power_avg_w"] for s in load])
    has_instant = any(s["power_instant_w"] is not None for s in load)

    # NVML-based sustained recovery: after load ends, earliest time after which
    # BOTH power stays within max(15 W, 5%) of idle AND SM clock is no longer
    # stuck in the throttled band between idle and peak boost clock.
    p_key = "power_instant_w" if has_instant else "power_avg_w"
    pre_p = [s[p_key] for s in pre if s[p_key] is not None]
    idle_p = statistics.median(pre_p) if pre_p else None
    pre_clk = [s["sm_mhz"] for s in pre if s.get("sm_mhz") is not None]
    idle_clk = statistics.median(pre_clk) if pre_clk else None
    load_clks = [s["sm_mhz"] for s in load if s.get("sm_mhz") is not None]
    peak_clk = max(load_clks) if load_clks else None
    settled_clk = (
        statistics.median(load_clks[3 * len(load_clks) // 4 :])
        if len(load_clks) >= 4
        else None
    )
    throttled_during_load = (
        peak_clk is not None
        and settled_clk is not None
        and peak_clk > settled_clk * 1.02
    )
    nvml_sustained_rec: float | None = None
    if idle_p is not None and post:
        p_tol = max(15.0, 0.05 * idle_p)
        last_unrecovered = -1
        for i, s in enumerate(post):
            pw = s[p_key]
            power_high = pw is not None and pw > idle_p + p_tol
            clk = s.get("sm_mhz")
            # Throttled clock: above idle (if idle < boost) yet below boost.
            clock_throttled = False
            if throttled_during_load and clk is not None:
                assert peak_clk is not None
                low_bound = (
                    (idle_clk + 50.0)
                    if (idle_clk is not None and idle_clk < peak_clk * 0.95)
                    else 0.0
                )
                clock_throttled = low_bound < clk < peak_clk * 0.99
            if power_high or clock_throttled:
                last_unrecovered = i
        if last_unrecovered + 1 < len(post):
            nvml_sustained_rec = post[last_unrecovered + 1]["t"] - t_load1
        else:
            nvml_sustained_rec = post[-1]["t"] - t_load1

    # Direct sustained recovery probe: 5 ms bursts at 0.25-3 s after 2 s load
    # compared with a rested burst (immune to 1 s power-sensor lag).
    probes: list[Mapping[str, Any]] = list(trace.get("sustained_probes") or [])
    probe_ratios = [
        (int(p["gap_ms"]), float(p["t_probe_s"]) / float(p["t_rested_s"]))
        for p in probes
        if float(p.get("t_rested_s") or 0.0) > 0
    ]
    probe_gap_ms, probe_saturated, probe_medians = _monotone_passing_gap(
        probe_ratios
    )
    probe_sustained_rec = (
        probe_gap_ms / 1e3 if probe_gap_ms is not None else None
    )
    # A probe faster than the rested burst (median ratio < 0.99) means the rested burst
    # paid a clock ramp-up that the probe, shortly after the load, did not.
    probe_ramp_detected = any(r < 0.99 for r in probe_medians.values())
    sustained_rec = (
        probe_sustained_rec
        if probe_sustained_rec is not None
        else nvml_sustained_rec
    )

    # Replay-by-replay throughput during the 2 s load
    replays: list[float] = list(trace.get("replay_times_s") or [])
    r1_vs_r2 = (
        replays[1] / replays[0]  # rate_1 / rate_2 = t_2 / t_1
        if len(replays) >= 2 and replays[0] > 0
        else None
    )
    # Check whether replay 2 already throttles (>1% slower than replay 1)
    throttling_early = (
        (replays[1] > replays[0] * 1.01) if len(replays) >= 2 else False
    )

    # Burst-pair sweep: smallest gap beyond which every gap passes (median t2/t1 <= 1.01).
    pairs: list[Mapping[str, Any]] = list(trace.get("burst_pairs") or [])
    pair_ratios = [
        (int(p["gap_ms"]), float(p["t2_s"]) / float(p["t1_s"]))
        for p in pairs
        if float(p.get("t1_s") or 0.0) > 0
    ]
    pair_gap_ms, pair_saturated, pair_medians = _monotone_passing_gap(
        pair_ratios
    )
    # Ramp-up warning: burst 1 slower than burst 2 (>1%) in the median at any gap.
    pair_ramp_detected = any(r < 0.99 for r in pair_medians.values())
    # Without a pre-roll, a ramp-up biases both tests: burst 1 and the rested burst start
    # from a low clock, so g_burst and g_sustained come out too short. If ramp-up persists
    # even with a pre-roll, the pre-roll was too short and pre_roll_gb must be increased.
    pre_roll_used = bool(trace.get("pre_roll_used", False))
    any_phase2_ramp = pair_ramp_detected or probe_ramp_detected
    biased_without_pre_roll = any_phase2_ramp and not pre_roll_used
    ramp_persisted_with_pre_roll = any_phase2_ramp and pre_roll_used

    return {
        "case_id": trace["case_id"],
        "has_instant_power": has_instant,
        "clock_settle_s": clock_settle,
        "power_instant_settle_s": p_inst_settle,
        "power_avg_settle_s": p_avg_settle,
        "sustained_recovery_s": sustained_rec,
        "sustained_nvml_recovery_s": nvml_sustained_rec,
        "sustained_probe_recovery_s": probe_sustained_rec,
        "sustained_probe_saturated": probe_saturated,
        "sustained_probe_medians": probe_medians,
        "sustained_probe_ramp_detected": probe_ramp_detected,
        "replay1_vs_replay2_rate_ratio": r1_vs_r2,
        "throttling_within_first_replay": throttling_early,
        "burst_pair_gap_ms": pair_gap_ms,
        "burst_pair_saturated": pair_saturated,
        "burst_pair_medians": pair_medians,
        "burst_pair_ramp_detected": pair_ramp_detected,
        "pre_roll_used": pre_roll_used,
        "biased_without_pre_roll": biased_without_pre_roll,
        "ramp_persisted_with_pre_roll": ramp_persisted_with_pre_roll,
        "n_load_replays": len(replays),
    }


def recommend_params(
    analyses: Sequence[Mapping[str, Any]],
    *,
    tail_s: float = TAIL_S,
) -> dict[str, Any]:
    """Derive `L`, `g_burst`, `g_sustained`, and `use_pre_roll` from pilot analyses."""
    settle_vals: list[float] = []
    for a in analyses:
        if a.get("clock_settle_s") is not None:
            settle_vals.append(float(a["clock_settle_s"]))
        p_settle = (
            a.get("power_instant_settle_s")
            if a.get("has_instant_power")
            else a.get("power_avg_settle_s")
        )
        if p_settle is not None:
            settle_vals.append(float(p_settle))
    max_settle = max(settle_vals) if settle_vals else 0.2
    lead_in = max(tail_s, max_settle + tail_s)

    pair_gaps_s = [
        float(a["burst_pair_gap_ms"]) / 1e3
        for a in analyses
        if a.get("burst_pair_gap_ms") is not None
    ]
    g_burst = max(0.100, 1.5 * (max(pair_gaps_s) if pair_gaps_s else 0.0))

    rec_vals = [
        float(a["sustained_recovery_s"])
        for a in analyses
        if a.get("sustained_recovery_s") is not None
    ]
    g_sustained = max(1.000, 1.5 * (max(rec_vals) if rec_vals else 0.0))

    ratios = [
        float(a["replay1_vs_replay2_rate_ratio"])
        for a in analyses
        if a.get("replay1_vs_replay2_rate_ratio") is not None
    ]
    use_pre_roll = any(r < 0.99 for r in ratios) or any(
        bool(a.get("pre_roll_used"))
        or bool(a.get("burst_pair_ramp_detected"))
        or bool(a.get("sustained_probe_ramp_detected"))
        for a in analyses
    )

    # A saturated test found no recovery within the gaps tested, so 1.5 x the largest
    # gap is not known to suffice; a biased test ran without a needed pre-roll.
    warnings: list[str] = []
    for a in analyses:
        cid = a.get("case_id")
        if a.get("burst_pair_saturated"):
            warnings.append(
                f"{cid}: burst 2 never matched burst 1 up to the largest pair gap; "
                "extend PILOT_PAIR_GAPS_MS before trusting g_burst"
            )
        if a.get("sustained_probe_saturated"):
            warnings.append(
                f"{cid}: no probe matched the rested burst up to the largest probe gap; "
                "extend PILOT_SUSTAINED_PROBES_MS before trusting g_sustained"
            )
        if a.get("biased_without_pre_roll"):
            warnings.append(
                f"{cid}: burst 1 or the rested burst lagged without a pre-roll, so "
                "g_burst and g_sustained are biased short; rerun Phase 2 with the pre-roll"
            )
        if a.get("ramp_persisted_with_pre_roll"):
            warnings.append(
                f"{cid}: ramp-up persisted even with the pre-roll; increase pre_roll_gb"
            )
    return {
        "lead_in": round(lead_in, 4),
        "g_burst": round(g_burst, 4),
        "g_sustained": round(g_sustained, 4),
        "tail_s": tail_s,
        "use_pre_roll": use_pre_roll,
        "pre_roll_gb": 4.0 if use_pre_roll else 0.0,
        "any_throttling_before_5ms": any(
            bool(a.get("throttling_within_first_replay")) for a in analyses
        ),
        "burst_pair_saturated": any(
            bool(a.get("burst_pair_saturated")) for a in analyses
        ),
        "sustained_probe_saturated": any(
            bool(a.get("sustained_probe_saturated")) for a in analyses
        ),
        "biased_without_pre_roll": any(
            bool(a.get("biased_without_pre_roll")) for a in analyses
        ),
        "ramp_persisted_with_pre_roll": any(
            bool(a.get("ramp_persisted_with_pre_roll")) for a in analyses
        ),
        "warnings": warnings,
        "ok": not warnings,
    }


def phase2_rerun_needed(
    analyses: Sequence[Mapping[str, Any]], *, pre_roll_used: bool
) -> bool:
    """Phase 2 must be rerun with the pre-roll when it ran without one and found a ramp-up."""
    return (not pre_roll_used) and any(
        bool(a.get("biased_without_pre_roll")) for a in analyses
    )


def params_from_pilot(
    pilot_path: Path,
    *,
    force: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[SweepParams, dict[str, Any]]:
    """Build `SweepParams` from a saved pilot JSON file and apply any explicit overrides.

    Refuses to start when `recommended["ok"]` is False unless `force=True`.
    Returns `(params, pilot_meta)` where `pilot_meta` records provenance for the
    sweep output.
    """
    raw = json.loads(pilot_path.read_text(encoding="utf-8"))
    res = raw.get("result", raw)
    if not isinstance(res, dict) or "recommended" not in res:
        raise ValueError(f"{pilot_path}: missing 'recommended' pilot block")
    rec = res["recommended"]
    ok = bool(rec.get("ok", True))
    warnings = list(rec.get("warnings") or [])
    if not ok and not force:
        joined = "; ".join(warnings) if warnings else "pilot ok=false"
        raise ValueError(
            f"pilot {pilot_path} is not ok ({joined}); fix the pilot or pass --force"
        )
    base: dict[str, Any] = {
        "g_burst": float(rec["g_burst"]),
        "g_sustained": float(rec["g_sustained"]),
        "lead_in": float(rec["lead_in"]),
        "tail_s": float(rec.get("tail_s", TAIL_S)),
        "pre_roll_gb": float(rec.get("pre_roll_gb", 0.0)),
    }
    for k, v in (overrides or {}).items():
        if v is not None:
            base[k] = v
    meta = {
        "file": str(pilot_path),
        "ok": ok,
        "forced": bool(force and not ok),
        "warnings": warnings,
        "uuid": (res.get("identity") or {}).get("uuid"),
        "recommended": rec,
    }
    return SweepParams(**base), meta


# ----------------------------------------------------------------------------- GPU kernel builders & runner


def _make_matrix(rows: int, cols: int, data: str, dtype: Any) -> Any:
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


def _build_case_pool(
    case: SweepCase, r_copies: int
) -> tuple[list[Callable[[], Any]], list[Any]]:
    """Allocate `r_copies` rotating inputs on CUDA and return `(call_pool, refs)`.

    `call_pool[k]` executes the case using copy `k` (`0 <= k < r_copies`).
    `refs` keeps all allocated tensors alive until the caller frees them.
    """
    import torch

    p = case.params
    refs: list[Any] = []
    pool: list[Callable[[], Any]] = []

    if case.kind == "gemm":
        M, N, K = int(p["M"]), int(p["N"]), int(p["K"])
        if case.kernel == "cublas_bf16":
            x = _make_matrix(M, K, case.data, torch.bfloat16)
            ws = [
                _make_matrix(N, K, case.data, torch.bfloat16)
                for _ in range(r_copies)
            ]
            refs.extend([x, *ws])
            pool = [partial(torch.matmul, x, w.t()) for w in ws]
        else:
            x = _make_matrix(M, K, case.data, torch.float8_e4m3fn)
            ws = [
                _make_matrix(N, K, case.data, torch.float8_e4m3fn)
                for _ in range(r_copies)
            ]
            one = torch.ones((), device="cuda", dtype=torch.float32)
            refs.extend([x, one, *ws])
            if case.kernel in ("cublas_fp8", "cublas_fp8_fast"):
                fast = case.kernel == "cublas_fp8_fast"
                pool = [partial(_scaled_mm, x, w.t(), one, fast) for w in ws]
            elif case.kernel == "cutlass_fp8":
                from vllm import _custom_ops as ops

                scale_a = torch.ones(M, 1, device="cuda", dtype=torch.float32)
                scale_b = one.view(1, 1)
                refs.extend([scale_a, scale_b])
                pool = [
                    partial(
                        ops.cutlass_scaled_mm,
                        x,
                        w.t(),
                        scale_a,
                        scale_b,
                        torch.bfloat16,
                    )
                    for w in ws
                ]
            else:
                raise ValueError(f"unknown GEMM kernel {case.kernel!r}")
        return pool, refs

    if case.kind == "attention":
        B, Sq, Sk = int(p["B"]), int(p["Sq"]), int(p["Sk"])
        Hq, Hkv, d = int(p["Hq"]), int(p["Hkv"]), int(p["d"])
        scale = d**-0.5
        if case.kernel == "fa3_ref":
            from vllm.vllm_flash_attn import flash_attn_varlen_func

            q = torch.randn(B * Sq, Hq, d, device="cuda", dtype=torch.bfloat16)
            cu = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * Sq
            refs.extend([q, cu])
            for _ in range(r_copies):
                k = torch.randn(
                    B * Sk, Hkv, d, device="cuda", dtype=torch.bfloat16
                )
                v = torch.randn_like(k)
                refs.extend([k, v])
                pool.append(
                    partial(
                        flash_attn_varlen_func,
                        q,
                        k,
                        v,
                        max_seqlen_q=Sq,
                        cu_seqlens_q=cu,
                        max_seqlen_k=Sk,
                        cu_seqlens_k=cu,
                        softmax_scale=scale,
                        causal=False,
                        fa_version=3,
                    )
                )
        elif case.kernel == "fa4_td":
            from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

            q = torch.randn(B * Sq, Hq, d, device="cuda", dtype=torch.bfloat16)
            cq = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * Sq
            ck = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * Sk
            dc = torch.zeros(B, device="cuda", dtype=torch.int32)
            refs.extend([q, cq, ck, dc])
            for _ in range(r_copies):
                k = torch.randn(
                    B * Sk, Hkv, d, device="cuda", dtype=torch.bfloat16
                )
                v = torch.randn_like(k)
                refs.extend([k, v])
                pool.append(
                    partial(
                        _flash_attn_fwd,
                        q,
                        k,
                        v,
                        cu_seqlens_q=cq,
                        cu_seqlens_k=ck,
                        max_seqlen_q=Sq,
                        max_seqlen_k=Sk,
                        softmax_scale=scale,
                        causal=True,
                        dynamic_causal=dc,
                    )
                )
        elif case.kernel == "fa4_ar_paged":
            from vllm.vllm_flash_attn import flash_attn_varlen_func

            block_size = int(p.get("block_size", PAGED_BLOCK_SIZE))
            blocks_per_seq = math.ceil(Sk / block_size)
            total_blocks = B * blocks_per_seq
            q = torch.randn(B * Sq, Hq, d, device="cuda", dtype=torch.bfloat16)
            out_buf = torch.empty_like(q)
            cq = torch.arange(0, B + 1, device="cuda", dtype=torch.int32) * Sq
            seqused_k = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
            block_table = torch.arange(
                total_blocks, device="cuda", dtype=torch.int32
            ).view(B, blocks_per_seq)
            refs.extend([q, out_buf, cq, seqused_k, block_table])
            for _ in range(r_copies):
                k_cache = torch.randn(
                    total_blocks,
                    block_size,
                    Hkv,
                    d,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                v_cache = torch.randn_like(k_cache)
                refs.extend([k_cache, v_cache])
                pool.append(
                    partial(
                        flash_attn_varlen_func,
                        q=q,
                        k=k_cache,
                        v=v_cache,
                        out=out_buf,
                        cu_seqlens_q=cq,
                        max_seqlen_q=Sq,
                        seqused_k=seqused_k,
                        max_seqlen_k=Sk,
                        softmax_scale=1.0,  # Gemma 4 uses Q/K norms, scale=1.0
                        causal=True,
                        block_table=block_table,
                        fa_version=4,
                    )
                )
        else:
            raise ValueError(f"unknown attention kernel {case.kernel!r}")
        return pool, refs

    if case.kind == "memory":
        numel = int(p["numel"])
        for _ in range(r_copies):
            x = torch.empty(
                numel, dtype=torch.bfloat16, device="cuda"
            ).normal_()
            y = torch.empty_like(x)
            refs.extend([x, y])
            if case.kernel == "read":
                pool.append(partial(torch.sum, x, dtype=torch.float32))
            elif case.kernel == "copy":
                pool.append(partial(y.copy_, x))
            elif case.kernel == "write":
                pool.append(partial(y.fill_, 1.0))
            else:
                raise ValueError(f"unknown memory kernel {case.kernel!r}")
        return pool, refs

    raise ValueError(f"unknown case kind {case.kind!r}")


def _capture_graph(
    call_pool: Sequence[Callable[[], Any]], n_calls: int
) -> tuple[Any, float]:
    """Capture `n_calls` rotating calls into one CUDA graph and return `(graph, t_w)`.

    Runs one untimed replay before timing `t_w` so graph instantiation and
    upload overhead are excluded from `t_w`.
    """
    import torch

    r_copies = len(call_pool)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(n_calls):
            call_pool[i % r_copies]()
    # Untimed replay absorbs first-replay graph instantiation/upload overhead.
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    stop.record()
    stop.synchronize()
    return graph, start.elapsed_time(stop) / 1e3


def _warmup_and_build_graph(
    call_pool: Sequence[Callable[[], Any]],
) -> tuple[Any, int, float, float, bool]:
    """Step 2 of the protocol: eager/side-stream warm-up, `n` choice, graph capture."""
    import torch

    r_copies = len(call_pool)
    # 3 eager calls, timing the third with CUDA events -> t_eager
    call_pool[0]()
    call_pool[1 % r_copies]()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    call_pool[2 % r_copies]()
    stop.record()
    stop.synchronize()
    t_eager = max(start.elapsed_time(stop) / 1e3, 1e-9)

    # 2 calls on a side stream (PyTorch CUDA-graph requirement)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call_pool[0]()
        call_pool[1 % r_copies]()
    torch.cuda.current_stream().wait_stream(side)

    t_trial: float | None = None
    if t_eager <= EAGER_SKIP_TRIAL_S:
        trial_n = max(r_copies, 10)
        trial_graph, _ = _capture_graph(call_pool, trial_n)
        ts: list[float] = []
        for _ in range(3):
            start.record()
            trial_graph.replay()
            stop.record()
            stop.synchronize()
            ts.append(start.elapsed_time(stop) / 1e3 / trial_n)
        t_trial = statistics.median(ts)
        del trial_graph

    n_calls, r_gt_n = choose_n_calls(t_eager, r_copies, t_trial_s=t_trial)
    graph, t_w = _capture_graph(call_pool, n_calls)
    return graph, n_calls, t_w, t_eager, r_gt_n


def _thermal_warmup(seconds: float) -> None:
    """Run a sustained BF16 8192^3 GEMM for `seconds` to stabilize die temperature."""
    if seconds <= 0:
        return
    import torch

    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for _ in range(10):
            torch.matmul(a, b)
        torch.cuda.synchronize()
    del a, b
    torch.cuda.empty_cache()


def run_case(
    case: SweepCase,
    params: SweepParams,
    *,
    nvml_dev: _NVMLDevice | None = None,
    pre_roll_fn: Callable[[], Any] | None = None,
    patches: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Run one `SweepCase` in burst then sustained mode, returning two rows."""
    import torch

    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(props.L2_cache_size)
    max_bytes = int(props.total_memory * params.hbm_budget_frac)
    r_copies, r_short_of_l2 = copies_for_l2(
        case.read_bytes, l2_bytes, max_bytes=max_bytes
    )

    call_pool, refs = _build_case_pool(case, r_copies)
    try:
        graph, n_calls, t_w, t_eager, r_gt_n = _warmup_and_build_graph(
            call_pool
        )
        long_window = t_w > LONG_WINDOW_S

        # Step 3: Burst (g_sustained before W1, g_burst before W2..W5)
        burst_times: list[float] = []
        b_start = torch.cuda.Event(enable_timing=True)
        b_stop = torch.cuda.Event(enable_timing=True)
        for w_idx in range(N_WINDOWS):
            time.sleep(params.g_sustained if w_idx == 0 else params.g_burst)
            if pre_roll_fn is not None:
                pre_roll_fn()
            b_start.record()
            graph.replay()
            b_stop.record()
            b_stop.synchronize()
            burst_times.append(b_start.elapsed_time(b_stop) / 1e3 / n_calls)
        burst_temp = nvml_dev.read().temp_c if nvml_dev is not None else None

        # Step 4: Sustained (k_lead untimed + 5 contiguous timed windows, 1 sync)
        k_lead = max(1, math.ceil(params.lead_in / max(t_w, 1e-6)))
        s_events = [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(N_WINDOWS)
        ]
        if nvml_dev is not None:
            sampler_cm: Any = NVMLSampler(nvml_dev, NVML_INTERVAL_S)
        else:
            sampler_cm = contextlib.nullcontext()
        with sampler_cm as sampler:
            for _ in range(k_lead):
                graph.replay()
            for ev_start, ev_stop in s_events:
                ev_start.record()
                graph.replay()
                ev_stop.record()
            torch.cuda.synchronize()
            t_end = time.monotonic()
        sust_times = [
            ev_s.elapsed_time(ev_e) / 1e3 / n_calls for ev_s, ev_e in s_events
        ]
        nvml_summary = (
            summarize_tail(
                sampler.samples,
                t_end,
                params.tail_s,
                interval_s=NVML_INTERVAL_S,
            )
            if sampler is not None
            else {
                "sm_mhz": None,
                "power_w": None,
                "power_avg_w": None,
                "power_instant_w": None,
                "power_source": "none",
                "temp_c": None,
                "n_nvml_samples": 0,
                "expected_nvml_samples": 0,
                "nvml_low_samples": False,
            }
        )
    finally:
        # Step 5: Free inputs immediately
        del call_pool, refs
        with contextlib.suppress(NameError):
            del graph
        torch.cuda.empty_cache()

    base_flags = {
        "long_window": long_window,
        "r_short_of_l2": r_short_of_l2,
        "r_gt_n": r_gt_n,
    }
    base: dict[str, Any] = {
        "case_id": case.case_id,
        "group": case.group,
        "kind": case.kind,
        "kernel": case.kernel,
        "dtype": case.dtype,
        "data": case.data,
        "params": dict(case.params),
        "flops": case.flops,
        "bytes": case.bytes_total,
        "read_bytes": case.read_bytes,
        "n": n_calls,
        "R": r_copies,
        "t_eager_s": t_eager,
        "window_s": t_w,
        "flags": base_flags,
        "patches": list(patches),
    }

    def _row(
        mode: str, ts: list[float], extra: dict[str, Any]
    ) -> dict[str, Any]:
        t_med = statistics.median(ts)
        return {
            **base,
            "mode": mode,
            "t_s": t_med,
            "t_min_s": min(ts),
            "t_max_s": max(ts),
            "TFLOPs": (case.flops / t_med / 1e12) if case.flops > 0 else None,
            "TBps": (case.bytes_total / t_med / 1e12)
            if case.bytes_total > 0
            else None,
            **extra,
        }

    sust_flags = {
        **base_flags,
        "nvml_low_samples": bool(nvml_summary["nvml_low_samples"]),
    }
    return [
        _row("burst", burst_times, {"temp_c": burst_temp}),
        _row(
            "sustained",
            sust_times,
            {"k_lead": k_lead, "flags": sust_flags, **nvml_summary},
        ),
    ]


# ----------------------------------------------------------------------------- pilot & sweep runners


def _pilot_cases() -> list[SweepCase]:
    return [
        _gemm_case("pilot", "bf16_8192", 8192, 8192, 8192, "cublas_bf16"),
        _gemm_case(
            "pilot", "fp8_fast_ceiling", 2048, 2816, 4096, "cublas_fp8_fast"
        ),
        SweepCase(
            case_id="pilot:fa3_d128:B2_S16384:bf16",
            group="pilot",
            kind="attention",
            kernel="fa3_ref",
            dtype="bf16",
            data="normal",
            flops=4 * 2 * 16 * 16384 * 16384 * 128,
            bytes_total=2 * 16384 * 4 * 16 * 128 * 2,
            read_bytes=2 * 16384 * 2 * 16 * 128 * 2,
            params={
                "B": 2,
                "C": 16384,
                "Sq": 16384,
                "Sk": 16384,
                "Hq": 16,
                "Hkv": 16,
                "d": 128,
            },
        ),
    ]


def _capture_test_cases() -> list[SweepCase]:
    all_c = generate_cases(cm.gemma4_26b(), shuffle=False)
    want = {
        "attn_td:fa4_global:B8_C16384:bf16",
        "attn_ar:fa4_paged_global:B8_C16384:bf16",
    }
    return [c for c in all_c if c.case_id in want]


def _make_pre_roll(pre_refs: list[Any], gb: float = 4.0) -> Callable[[], Any]:
    """Allocate the wake-up copy buffers (kept alive in `pre_refs`) and return the copy."""
    import torch

    numel = int(gb * 2**30) // 2
    px = torch.empty(numel, dtype=torch.bfloat16, device="cuda")
    py = torch.empty_like(px)
    pre_refs.extend([px, py])
    return partial(py.copy_, px)


def _timed_replay(
    graph: Any,
    n_calls: int,
    pre_roll_fn: Callable[[], Any] | None,
    start: Any,
    stop: Any,
) -> float:
    """One timed window (after the untimed pre-roll, if any): seconds per call."""
    if pre_roll_fn is not None:
        pre_roll_fn()
    start.record()
    graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / 1e3 / n_calls


def _pilot_phase2_case(
    case: SweepCase, r_copies: int, pre_roll_fn: Callable[[], Any] | None
) -> dict[str, Any]:
    """Phase 2 for one pilot case: rested baseline, sustained-recovery probes, burst pairs.

    Every rested burst and every 2 s probe load follows `PILOT_PROBE_REST_S` of idle,
    so that the probes measure recovery after one 2 s load rather than after a pile-up
    of loads; each probe gap and each pair gap is repeated, and the median decides.
    """
    import torch

    call_pool, refs = _build_case_pool(case, r_copies)
    try:
        graph, n_calls, t_w, _, _ = _warmup_and_build_graph(call_pool)
        k_2s = max(5, math.ceil(2.0 / max(t_w, 1e-6)))
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)

        rested_ts: list[float] = []
        for _ in range(PILOT_PAIR_REPEATS):
            time.sleep(PILOT_PROBE_REST_S)
            rested_ts.append(
                _timed_replay(graph, n_calls, pre_roll_fn, start, stop)
            )
        t_rested = statistics.median(rested_ts)

        # Sustained-recovery probes: rest -> 2 s load -> sleep gap -> one 5 ms burst.
        probes: list[dict[str, Any]] = []
        for gap_ms in PILOT_SUSTAINED_PROBES_MS:
            for rep in range(PILOT_PROBE_REPEATS):
                time.sleep(PILOT_PROBE_REST_S)
                for _ in range(k_2s):
                    graph.replay()
                torch.cuda.synchronize()
                time.sleep(gap_ms / 1e3)
                t_probe = _timed_replay(
                    graph, n_calls, pre_roll_fn, start, stop
                )
                probes.append(
                    {
                        "gap_ms": gap_ms,
                        "repeat": rep,
                        "t_probe_s": t_probe,
                        "t_rested_s": t_rested,
                        "rate_ratio_probe_over_rested": (
                            t_rested / t_probe if t_probe > 0 else None
                        ),
                    }
                )

        # Burst-pair sweep: 3 repeats per gap, pre-roll before both bursts if given.
        time.sleep(3.0)
        pairs: list[dict[str, Any]] = []
        for gap_ms in PILOT_PAIR_GAPS_MS:
            for rep in range(PILOT_PAIR_REPEATS):
                time.sleep(2.0)
                t1 = _timed_replay(graph, n_calls, pre_roll_fn, start, stop)
                if gap_ms > 0:
                    time.sleep(gap_ms / 1e3)
                t2 = _timed_replay(graph, n_calls, pre_roll_fn, start, stop)
                pairs.append(
                    {
                        "gap_ms": gap_ms,
                        "repeat": rep,
                        "t1_s": t1,
                        "t2_s": t2,
                        "rate_ratio_2_over_1": t1 / t2 if t2 > 0 else None,
                    }
                )
        return {
            "t_rested_s": t_rested,
            "pre_roll_used": pre_roll_fn is not None,
            "sustained_probes": probes,
            "burst_pairs": pairs,
        }
    finally:
        del call_pool, refs
        with contextlib.suppress(NameError):
            del graph
        torch.cuda.empty_cache()


def _pilot_phase2(
    cases: Sequence[SweepCase],
    traces: list[dict[str, Any]],
    pre_roll_fn: Callable[[], Any] | None,
) -> list[dict[str, Any]]:
    """Run Phase 2 on every pilot case, update its trace, and return the analyses."""
    analyses: list[dict[str, Any]] = []
    for case, trace in zip(cases, traces, strict=True):
        trace.update(_pilot_phase2_case(case, int(trace["R"]), pre_roll_fn))
        analysis = analyze_pilot_case(trace)
        analyses.append(analysis)
        print(json.dumps({"pilot_case": analysis}), flush=True)
    return analyses


def run_pilot(
    *,
    thermal_warmup_s: float = THERMAL_WARMUP_S,
    thermal_cooldown_s: float = THERMAL_COOLDOWN_S,
) -> dict[str, Any]:
    """Run the timing pilot, which chooses the gaps of `SweepParams`.

    Phase 1 runs the 2 s sustained load on every pilot case (after the thermal
    warm-up and a cooldown sleep so case 1 is not contaminated) to measure
    settling times and decide whether a wake-up pre-roll is needed.
    Phase 2 runs the rested baseline, the direct 5 ms sustained-recovery probes
    (0.25-3 s after a 2 s load, 3 repeats per gap, 5 s of rest before each load)
    and the 3x-repeated burst-pair sweep, using that pre-roll if adopted. If
    Phase 2 finds a ramp-up that Phase 1 missed, it is rerun with the pre-roll,
    and the first pass is kept in each trace as `phase2_without_pre_roll`.
    Finally, the capture test checks FA4 d=512 and AR paged decode for host
    synchronizations (async copies from pinned host memory are silently
    recorded by CUDA graph capture, which is acceptable for FA4).
    """
    import torch

    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(props.L2_cache_size)
    max_bytes = int(props.total_memory * 0.60)
    nvml_dev = _NVMLDevice(_visible_nvml_device())
    pre_refs: list[Any] = []
    try:
        identity = {
            **nvml_dev.identity(),
            "gpu": torch.cuda.get_device_name(),
            "l2_bytes": l2_bytes,
            "sm_count": int(props.multi_processor_count),
        }
        _thermal_warmup(thermal_warmup_s)
        if thermal_warmup_s > 0 and thermal_cooldown_s > 0:
            time.sleep(thermal_cooldown_s)

        pilot_cases = _pilot_cases()
        traces: list[dict[str, Any]] = []

        # Phase 1: 2 s sustained load + NVML settling + ramp-up check.
        for case in pilot_cases:
            r_copies, _ = copies_for_l2(
                case.read_bytes, l2_bytes, max_bytes=max_bytes
            )
            call_pool, refs = _build_case_pool(case, r_copies)
            try:
                graph, n_calls, t_w, _, _ = _warmup_and_build_graph(call_pool)
                k_2s = max(5, math.ceil(2.0 / max(t_w, 1e-6)))
                events = [
                    (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    for _ in range(k_2s)
                ]
                with NVMLSampler(nvml_dev, NVML_INTERVAL_S) as sampler:
                    time.sleep(3.0)
                    t_load_start = time.monotonic()
                    for ev_s, ev_e in events:
                        ev_s.record()
                        graph.replay()
                        ev_e.record()
                    torch.cuda.synchronize()
                    t_load_end = time.monotonic()
                    time.sleep(3.0)
                    t_post_end = time.monotonic()

                replay_times = [
                    ev_s.elapsed_time(ev_e) / 1e3 / n_calls
                    for ev_s, ev_e in events
                ]
                traces.append(
                    {
                        "case_id": case.case_id,
                        "n": n_calls,
                        "R": r_copies,
                        "window_s": t_w,
                        "flops": case.flops,
                        "t_load_start": t_load_start,
                        "t_load_end": t_load_end,
                        "t_post_end": t_post_end,
                        "replay_times_s": replay_times,
                        "sustained_probes": [],
                        "burst_pairs": [],
                        "nvml": [asdict(s) for s in sampler.samples],
                    }
                )
            finally:
                del call_pool, refs
                with contextlib.suppress(NameError):
                    del graph
                torch.cuda.empty_cache()

        # Decide the pre-roll before running recovery probes and burst pairs.
        prelim = [analyze_pilot_case(tr) for tr in traces]
        pre_roll_fn: Callable[[], Any] | None = None
        if recommend_params(prelim)["use_pre_roll"]:
            pre_roll_fn = _make_pre_roll(pre_refs)

        # Phase 2: rested baseline, repeated sustained-recovery probes, burst pairs.
        analyses = _pilot_phase2(pilot_cases, traces, pre_roll_fn)
        # If Phase 2 found a ramp-up that Phase 1 missed, its probes and pairs ran without
        # the pre-roll and are biased short: rerun them with it, keeping the first pass.
        phase2_rerun = phase2_rerun_needed(
            analyses, pre_roll_used=pre_roll_fn is not None
        )
        if phase2_rerun:
            for trace in traces:
                trace["phase2_without_pre_roll"] = {
                    k: trace[k]
                    for k in ("t_rested_s", "sustained_probes", "burst_pairs")
                }
            pre_roll_fn = _make_pre_roll(pre_refs)
            analyses = _pilot_phase2(pilot_cases, traces, pre_roll_fn)

        # CUDA-graph capture test for FA4 d=512 and AR paged decode.
        # Note: catches host syncs (which raise); async copies from pinned host
        # memory are silently recorded into the graph (acceptable for FA4).
        capture_tests: list[dict[str, Any]] = []
        for c in _capture_test_cases():
            entry: dict[str, Any] = {
                "case_id": c.case_id,
                "ok": False,
                "note": "catches host syncs; async pinned H2D copies are recorded",
            }
            try:
                pool, refs = _build_case_pool(c, 1)
                try:
                    g, n_c, tw, te, _ = _warmup_and_build_graph(pool)
                    entry.update(ok=True, n=n_c, window_s=tw, t_eager_s=te)
                    del g
                finally:
                    del pool, refs
                    torch.cuda.empty_cache()
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            capture_tests.append(entry)
            print(json.dumps({"capture_test": entry}), flush=True)

        recommended = recommend_params(analyses)
        return {
            "protocol": PROTOCOL_VERSION,
            "kind": "pilot",
            "identity": identity,
            "analyses": analyses,
            "recommended": recommended,
            "phase2_rerun_with_pre_roll": phase2_rerun,
            "capture_tests": capture_tests,
            "traces": traces,
            "seconds": time.time() - t0,
        }
    finally:
        del pre_refs
        nvml_dev.close()


def run_sweep(
    params: SweepParams | None = None,
    *,
    cases: Sequence[SweepCase] | None = None,
    spread_only: bool = False,
    jsonl_path: Path | None = None,
    on_commit: Callable[[], None] | None = None,
    commit_every: int = 20,
    pilot_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the full (or 20-case spread) burst-and-sustained sweep."""
    import torch

    params = params or SweepParams()
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    nvml_dev = _NVMLDevice(_visible_nvml_device())
    pre_refs: list[Any] = []
    pre_roll_fn: Callable[[], Any] | None = None
    try:
        identity = {
            **nvml_dev.identity(),
            "gpu": torch.cuda.get_device_name(),
            "l2_bytes": int(props.L2_cache_size),
            "sm_count": int(props.multi_processor_count),
        }
        _thermal_warmup(params.thermal_warmup_s)
        if params.thermal_warmup_s > 0 and params.thermal_cooldown_s > 0:
            time.sleep(params.thermal_cooldown_s)
        if params.pre_roll_gb > 0:
            pre_roll_fn = _make_pre_roll(pre_refs, params.pre_roll_gb)

        if cases is None:
            all_cases = generate_cases(seed=params.seed, shuffle=True)
            run_cases = (
                spread_cases(all_cases) if spread_only else list(all_cases)
            )
        else:
            run_cases = list(cases)

        rows: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        fh = None
        if jsonl_path is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            fh = jsonl_path.open("w", encoding="utf-8")
        try:
            for idx, case in enumerate(run_cases, start=1):
                try:
                    pair = run_case(
                        case,
                        params,
                        nvml_dev=nvml_dev,
                        pre_roll_fn=pre_roll_fn,
                    )
                    rows.extend(pair)
                    for row in pair:
                        line = json.dumps(row)
                        print(line, flush=True)
                        if fh is not None:
                            fh.write(line + "\n")
                except Exception as e:
                    err = {
                        "case_id": case.case_id,
                        "group": case.group,
                        "kernel": case.kernel,
                        "error": f"{type(e).__name__}: {str(e)[:400]}",
                    }
                    errors.append(err)
                    line = json.dumps(err)
                    print(line, flush=True)
                    if fh is not None:
                        fh.write(line + "\n")
                    with contextlib.suppress(Exception):
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                if fh is not None:
                    fh.flush()
                if on_commit is not None and idx % commit_every == 0:
                    on_commit()
        finally:
            if fh is not None:
                fh.close()
            if on_commit is not None:
                on_commit()

        return {
            "protocol": PROTOCOL_VERSION,
            "kind": "spread" if spread_only else "sweep",
            "gpu": identity["gpu"],
            "identity": identity,
            "pilot": dict(pilot_meta) if pilot_meta is not None else None,
            "params": asdict(params),
            "n_cases": len(run_cases),
            "rows": rows,
            "errors": errors,
            "seconds": time.time() - t0,
        }
    finally:
        del pre_refs, pre_roll_fn
        nvml_dev.close()


# ----------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for GPU containers; prints `RESULT <json>` last."""
    ap = argparse.ArgumentParser(description="Burst-and-sustained GPU sweep.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pil = sub.add_parser(
        "pilot",
        help="Run the ~12-minute timing pilot (~23 min if Phase 2 reruns).",
    )
    p_pil.add_argument("--thermal-warmup", type=float, default=THERMAL_WARMUP_S)
    p_pil.add_argument("--out", type=str, default="")

    p_run = sub.add_parser("run", help="Run the full or 20-case spread sweep.")
    p_run.add_argument("--spread", action="store_true")
    p_run.add_argument(
        "--pilot",
        type=str,
        default="",
        help="Path to a pilot JSON file whose recommended parameters seed the sweep.",
    )
    p_run.add_argument(
        "--force",
        action="store_true",
        help="Run even when the pilot recommendation has ok=false.",
    )
    p_run.add_argument("--g-burst", type=float, default=None)
    p_run.add_argument("--g-sustained", type=float, default=None)
    p_run.add_argument("--lead-in", type=float, default=None)
    p_run.add_argument("--tail", type=float, default=None)
    p_run.add_argument("--pre-roll-gb", type=float, default=None)
    p_run.add_argument("--thermal-warmup", type=float, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--out-jsonl", type=str, default="")
    p_run.add_argument("--out", type=str, default="")

    args = ap.parse_args(argv)
    if args.cmd == "pilot":
        res = run_pilot(thermal_warmup_s=args.thermal_warmup)
    else:
        overrides = {
            "g_burst": args.g_burst,
            "g_sustained": args.g_sustained,
            "lead_in": args.lead_in,
            "tail_s": args.tail,
            "pre_roll_gb": args.pre_roll_gb,
            "thermal_warmup_s": args.thermal_warmup,
            "seed": args.seed,
        }
        pilot_meta: dict[str, Any] | None = None
        if args.pilot:
            params, pilot_meta = params_from_pilot(
                Path(args.pilot), force=args.force, overrides=overrides
            )
        else:
            params = SweepParams(
                **{k: v for k, v in overrides.items() if v is not None}
            )
        res = run_sweep(
            params,
            spread_only=args.spread,
            jsonl_path=Path(args.out_jsonl) if args.out_jsonl else None,
            pilot_meta=pilot_meta,
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, default=str))
    print("RESULT " + json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
