r"""What a GPU can do: datasheet rates, and the empirical ceilings measured on it.

A roofline needs two rates per kernel: a compute rate $\pi$ (FLOP/s) and a memory bandwidth
$\beta$ (bytes/s). A kernel with $F$ FLOPs and $Q$ bytes of HBM traffic cannot finish faster than
$\max(F/\pi, Q/\beta)$.

Two sources give these rates:

- the **datasheet** (`DATASHEETS`): peak rates at the boost clock, which no real kernel reaches;
- the **empirical ceilings** (`Ceilings`): the highest rates that large, well-tuned kernels sustain
  on this GPU, measured by `roofscope.measure.ceilings` at the clock the GPU actually holds under
  its power cap. The book uses these.

Units: FLOP/s and bytes/s throughout; sizes in bytes.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Datasheet:
    """Peak rates of one GPU as its vendor states them (dense, no structured sparsity)."""

    name: str
    bf16_flops: float  # dense BF16 tensor-core rate, FLOP/s
    fp8_flops: (
        float | None
    )  # dense FP8 rate, FLOP/s; None when the GPU has no FP8 tensor cores
    hbm_bytes_per_s: float  # HBM bandwidth, bytes/s
    memory_bytes: float  # HBM capacity, bytes, as nvidia-smi reports it (the "141 GB" of an H200 are GiB)
    compute_capability: int  # 80 (Ampere), 90 (Hopper), 100 (Blackwell)


MIB = 2**20

DATASHEETS: dict[str, Datasheet] = {
    "h200": Datasheet("H200 SXM", 989e12, 1979e12, 4.8e12, 143771 * MIB, 90),
    "h100": Datasheet("H100 SXM", 989e12, 1979e12, 3.35e12, 81559 * MIB, 90),
    "b200": Datasheet("B200", 2250e12, 4500e12, 8.0e12, 183359 * MIB, 100),
    "a100": Datasheet(
        "A100 SXM 80 GB", 312e12, None, 2.039e12, 81920 * MIB, 80
    ),
}


# ----------------------------------------------------------------------------- empirical ceilings

#: Cost-model classes whose FLOPs are GEMMs on the weights, which run in FP8 when the weights are
#: FP8. The other classes (attention, the vocabulary head) stay in BF16.
WEIGHT_GEMM_CLASSES = ("dense", "expert", "shared")
ATTENTION_CLASSES = ("attnG", "attnW")


@dataclass(frozen=True)
class Ceilings:
    """The rates a component's roofline is drawn with.

    `pi_bf16` and `pi_fp8` are GEMM rates, `pi_attn` the attention rate and `beta` the HBM
    bandwidth. `sources` says, for each rate, which measurement it came from.
    """

    pi_bf16: float
    pi_fp8: float
    pi_attn: float
    beta: float
    sources: Mapping[str, Any] = field(default_factory=dict)

    def pi(self, cost_class: str, fp8: bool) -> float:
        """Compute ceiling of one cost-model class: FP8 or BF16 GEMMs for the weight GEMMs, the
        attention ceiling for attention, BF16 GEMMs for everything else (the head).
        """
        if cost_class in WEIGHT_GEMM_CLASSES:
            return self.pi_fp8 if fp8 else self.pi_bf16
        if cost_class in ATTENTION_CLASSES:
            return self.pi_attn
        return self.pi_bf16

    def as_dict(self) -> dict[str, float]:
        """Serialize the four ceiling rates to a plain dictionary."""
        return {
            "pi_bf16": self.pi_bf16,
            "pi_fp8": self.pi_fp8,
            "pi_attn": self.pi_attn,
            "beta": self.beta,
        }

    @classmethod
    def from_datasheet(cls, sheet: Datasheet) -> Ceilings:
        """The datasheet as ceilings: attention gets the BF16 GEMM rate, as in the book's tables."""
        fp8 = (
            sheet.fp8_flops if sheet.fp8_flops is not None else sheet.bf16_flops
        )
        return cls(
            sheet.bf16_flops,
            fp8,
            sheet.bf16_flops,
            sheet.hbm_bytes_per_s,
            {"all": f"datasheet ({sheet.name})"},
        )

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Ceilings:
        """Construct ceilings from a dictionary of rates and sources."""
        return cls(
            float(d["pi_bf16"]),
            float(d["pi_fp8"]),
            float(d["pi_attn"]),
            float(d["beta"]),
            dict(d.get("sources") or d.get("src") or {}),
        )


def ceilings_from_measurements(
    ert: Mapping[str, Sequence[Mapping[str, Any]]],
    burst: Mapping[str, Any] | None = None,
) -> Ceilings:
    """Empirical ceilings from the measurements of `roofscope.measure.ceilings`.

    Each rate is the highest one measured on random data, over three kinds of runs:

    - the sustained sweeps (about 0.5 s per point, at the clock the GPU holds under its power cap):
      `bandwidth`, `gemm` and `attention`;
    - the dense GEMMs at the engine's own shapes (`shapes`), replayed in CUDA graphs of about 2 ms,
      which run at a higher clock;
    - optionally, a short `burst` measurement (`measure.ceilings burst`).

    Kernels in the engine run in bursts of a few milliseconds between memory-bound kernels, so the
    highest of these is the ceiling they face. Without an attention measurement the
    attention ceiling falls back to the BF16 GEMM ceiling.
    """
    candidates: dict[str, list[tuple[float, dict[str, Any]]]] = {
        "beta": [],
        "pi_bf16": [],
        "pi_fp8": [],
        "pi_attn": [],
    }
    for r in ert.get("bandwidth", []):
        if r["kind"] in ("read", "copy"):
            candidates["beta"].append(
                (r["TBps"] * 1e12, {**r, "how": "sustained"})
            )
    for r in ert.get("gemm", []):
        if r.get("data") == "normal" and r.get("TFLOPs"):
            dtype = r.get("dtype")
            if dtype == "bf16":
                key = "pi_bf16"
            elif dtype == "fp8":
                key = "pi_fp8"
            else:
                continue
            candidates[key].append(
                (r["TFLOPs"] * 1e12, {**r, "how": "sustained"})
            )
    for r in ert.get("shapes", []):
        for kernel in ("cublas_fp8_fast", "cutlass_vllm"):
            v = r.get(kernel) or {}
            shape = {
                "M": r["M"],
                "N": r["N"],
                "K": r["K"],
                "kernel": kernel,
                "how": "graph burst",
            }
            if v.get("TFLOPs"):
                candidates["pi_fp8"].append((v["TFLOPs"] * 1e12, shape))
            # The vocabulary head at a few tokens streams its weight: a
            # bandwidth measurement.
            if v.get("TBps") and r["name"] == "head" and r["M"] <= 8:
                candidates["beta"].append((v["TBps"] * 1e12, shape))
    for r in ert.get("attention", []):
        if r.get("TFLOPs"):
            candidates["pi_attn"].append(
                (r["TFLOPs"] * 1e12, {**r, "how": "sustained"})
            )
    if burst:
        square = {"M": 8192, "N": 8192, "K": 8192, "how": "burst"}
        bf16_peak = (burst.get("gemm_peak_bf16") or {}).get("flops")
        if bf16_peak:
            candidates["pi_bf16"].append((bf16_peak, square))
        fp8_peak = (burst.get("gemm_peak_fp8") or {}).get("flops")
        if fp8_peak:
            candidates["pi_fp8"].append((fp8_peak, square))
        hbm = burst.get("hbm") or {}
        for kind, column in (("read", "read_Bps"), ("copy", "copy_Bps")):
            if hbm.get(column):
                candidates["beta"].append(
                    (
                        hbm[column],
                        {"kind": kind, "GB": 4, "how": "burst"},
                    )
                )
    best: dict[str, float] = {}
    sources: dict[str, Any] = {}
    for key, values in candidates.items():
        if values:
            rate, source = max(values, key=lambda x: x[0])
            best[key], sources[key] = rate, source
    if "pi_fp8" not in best:
        best["pi_fp8"] = best["pi_bf16"]
        sources["pi_fp8"] = {"how": "BF16 GEMM ceiling (no FP8)"}
    if "pi_attn" not in best:
        best["pi_attn"] = best["pi_bf16"]
        sources["pi_attn"] = {"how": "BF16 GEMM ceiling"}
    return Ceilings(
        best["pi_bf16"], best["pi_fp8"], best["pi_attn"], best["beta"], sources
    )


def ceilings_from_sweep(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "burst",
    max_window_s: float = 10e-3,
) -> Ceilings:
    """Empirical ceilings from the unified burst-and-sustained sweep (`measure.sweep`).

    - Excludes rows flagged `r_short_of_l2` (partly served from L2, inflated)
      or `r_gt_n` (not all rotating copies fit inside one replay).
    - Burst ceilings (`mode="burst"`): highest rate on random (`data="normal"`)
      inputs among cases whose window lasts at most `max_window_s` (10 ms).
    - Sustained references (`mode="sustained"`): highest power-capped rate on
      random inputs (no window-duration cap).
    - Bandwidth `beta` comes strictly from memory `read` and `copy` kernels.
    """
    candidates: dict[str, list[tuple[float, dict[str, Any]]]] = {
        "beta": [],
        "pi_bf16": [],
        "pi_fp8": [],
        "pi_attn": [],
    }
    for r in rows:
        if r.get("mode") != mode:
            continue
        if r.get("data", "normal") != "normal":
            continue
        flags = r.get("flags") or {}
        if flags.get("r_short_of_l2") or flags.get("r_gt_n"):
            continue
        window_s = r.get("window_s")
        if mode == "burst":
            if flags.get("long_window"):
                continue
            if window_s is not None and float(window_s) > max_window_s:
                continue
        kind = r.get("kind")
        src = {
            "case_id": r.get("case_id"),
            "group": r.get("group"),
            "kernel": r.get("kernel"),
            "params": r.get("params"),
            "window_s": window_s,
            "sm_mhz": r.get("sm_mhz"),
            "power_w": r.get("power_w"),
            "how": f"sweep ({mode})",
        }
        if kind == "memory" and r.get("kernel") in ("read", "copy"):
            tbps = r.get("TBps")
            if tbps:
                candidates["beta"].append((float(tbps) * 1e12, src))
        elif kind == "gemm":
            tflops = r.get("TFLOPs")
            if not tflops:
                continue
            dtype = r.get("dtype")
            if dtype == "bf16":
                candidates["pi_bf16"].append((float(tflops) * 1e12, src))
            elif dtype == "fp8":
                candidates["pi_fp8"].append((float(tflops) * 1e12, src))
        elif kind == "attention":
            tflops = r.get("TFLOPs")
            if tflops:
                candidates["pi_attn"].append((float(tflops) * 1e12, src))

    best: dict[str, float] = {}
    sources: dict[str, Any] = {}
    for key, values in candidates.items():
        if values:
            rate, source = max(values, key=lambda x: x[0])
            best[key], sources[key] = rate, source
    if "pi_bf16" not in best or "beta" not in best:
        raise ValueError(
            f"sweep ({mode}) is missing required BF16 or memory rows"
        )
    if "pi_fp8" not in best:
        best["pi_fp8"] = best["pi_bf16"]
        sources["pi_fp8"] = {"how": "BF16 GEMM ceiling (no FP8)"}
    if "pi_attn" not in best:
        best["pi_attn"] = best["pi_bf16"]
        sources["pi_attn"] = {"how": "BF16 GEMM ceiling"}
    return Ceilings(
        best["pi_bf16"], best["pi_fp8"], best["pi_attn"], best["beta"], sources
    )


def sweep_summary(
    sweep: Mapping[str, Any],
    sweep_b: Mapping[str, Any] | None = None,
    *,
    max_window_s: float = 10e-3,
) -> dict[str, Any]:
    """Full analysis of a burst-and-sustained sweep (and optional second-GPU run).

    Returns burst ceilings, sustained power-limited references, per-case
    burst/sustained ratios with sustained FLOPs per cycle per SM, and
    GPU-to-GPU spread when `sweep_b` is provided.
    """
    rows: Sequence[Mapping[str, Any]] = sweep.get("rows") or []
    identity = sweep.get("identity") or {}
    sm_count = identity.get("sm_count")

    burst_ceil = ceilings_from_sweep(
        rows, mode="burst", max_window_s=max_window_s
    )
    sust_ceil = ceilings_from_sweep(
        rows, mode="sustained", max_window_s=math.inf
    )

    by_case: dict[str, dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        cid = str(r["case_id"])
        by_case.setdefault(cid, {})[str(r["mode"])] = r

    ratios: list[dict[str, Any]] = []
    for cid, modes in by_case.items():
        b_row = modes.get("burst")
        s_row = modes.get("sustained")
        if b_row is None or s_row is None:
            continue
        is_mem = b_row.get("kind") == "memory"
        metric = "TBps" if is_mem else "TFLOPs"
        b_rate = b_row.get(metric)
        s_rate = s_row.get(metric)
        ratio = (
            float(b_rate) / float(s_rate)
            if b_rate and s_rate and float(s_rate) > 0
            else None
        )
        sm_mhz = s_row.get("sm_mhz")
        flops_per_cycle_sm = (
            float(s_rate) * 1e12 / (float(sm_mhz) * 1e6 * int(sm_count))
            if (not is_mem and s_rate and sm_mhz and sm_count)
            else None
        )
        ratios.append(
            {
                "case_id": cid,
                "group": b_row.get("group"),
                "kind": b_row.get("kind"),
                "kernel": b_row.get("kernel"),
                "dtype": b_row.get("dtype"),
                "data": b_row.get("data"),
                "metric": metric,
                "burst_rate": b_rate,
                "sustained_rate": s_rate,
                "burst_to_sustained": ratio,
                "sm_mhz": sm_mhz,
                "power_w": s_row.get("power_w"),
                "temp_c": s_row.get("temp_c"),
                "flops_per_cycle_per_sm": flops_per_cycle_sm,
                "flags": {
                    **(b_row.get("flags") or {}),
                    **(s_row.get("flags") or {}),
                },
            }
        )

    spread: dict[str, Any] | None = None
    if sweep_b is not None:
        id_b = sweep_b.get("identity") or {}
        rows_b: Sequence[Mapping[str, Any]] = sweep_b.get("rows") or []
        idx_a = {(r["case_id"], r["mode"]): r for r in rows}
        diffs: list[dict[str, Any]] = []
        for rb in rows_b:
            ra = idx_a.get((rb["case_id"], rb["mode"]))
            if ra is None:
                continue
            metric = "TBps" if ra.get("kind") == "memory" else "TFLOPs"
            va, vb = ra.get(metric), rb.get(metric)
            if va and vb and float(va) > 0:
                rel = (float(vb) - float(va)) / float(va)
                diffs.append(
                    {
                        "case_id": rb["case_id"],
                        "mode": rb["mode"],
                        "metric": metric,
                        "rate_a": float(va),
                        "rate_b": float(vb),
                        "rel_diff": rel,
                    }
                )
        abs_diffs = [abs(d["rel_diff"]) for d in diffs]
        uuid_a, uuid_b = identity.get("uuid"), id_b.get("uuid")
        spread = {
            "uuid_a": uuid_a,
            "uuid_b": uuid_b,
            "distinct_gpus": bool(uuid_a and uuid_b and uuid_a != uuid_b),
            "n_compared": len(diffs),
            "median_abs_rel_diff": statistics.median(abs_diffs)
            if abs_diffs
            else None,
            "max_abs_rel_diff": max(abs_diffs) if abs_diffs else None,
            "cases": diffs,
        }

    return {
        "burst_ceilings": {
            **burst_ceil.as_dict(),
            "sources": dict(burst_ceil.sources),
        },
        "sustained_references": {
            **sust_ceil.as_dict(),
            "sources": dict(sust_ceil.sources),
        },
        "ratios": ratios,
        "spread": spread,
    }
