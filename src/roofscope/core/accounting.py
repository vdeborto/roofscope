"""Roofline-based time accounting of one measured point, and of a grid of points.

A measured point is one decoder at batch B and context C, run in two consecutive windows: the **profiled window P**, in which the profiler records every kernel, and the **timed
window T**, with the profiler off, whose wall-clock time per step is the step time t. This module
turns a point into its time accounting, in two stages:

1. `measure_point`: from the engine's records to measured times. The kernels of window P are
   labelled (`roofscope.core.labels`) and summed into measured components; the step time t comes
   from window T, less the time of roofscope's own routing kernels; idle time is t minus the
   kernel time, so that components, outside time and idle time add up to t.
2. `account_point`: from measured times to efficiencies. For each accounted component c, the cost
   model gives its FLOPs F_c and bytes Q_c at the measured routing, and the empirical ceilings give
   its roofline time

       tau_c = max(F_c / pi_c, Q_c / beta),    eta_c = tau_c / t_c,
       recoverable time  dt_c = max(0, t_c - tau_c / eta*_c),

   with eta*_c the efficiency of the best standalone kernel at that shape (0.8 when none was
   measured). Outside and idle time have no roofline and are recoverable in full. The step
   efficiency is eta = tau / t with tau = sum_c tau_c.

The two windows route differently at small batch (up to 2.2 times more experts in one window at
batch 1), so each component's roofline uses window P's expert count, like its time, and the step
roofline uses window T's.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from roofscope.core import costmodel as cm
from roofscope.core import trace as tr
from roofscope.core.components import BOOK, ComponentScheme, scheme_for
from roofscope.core.decoders import (
    CostModel,
    Decoder,
    step_cost,
    tokens_per_step,
)
from roofscope.core.hardware import Ceilings
from roofscope.core.labels import Labeler
from roofscope.core.routing import (
    RoutingWindows,
    routing_stats,
    uniform_distinct_experts,
)

#: eta*_c when no standalone kernel was timed at the component's shapes
DEFAULT_TARGET_EFFICIENCY = 0.8


# ----------------------------------------------------------------------------- stage 1: measure


def measure_point(
    run: Mapping[str, Any],
    graph_kernels: Sequence[tr.Kernel],
    eager_kernels: Sequence[tr.Kernel] | None,
    routing: RoutingWindows | None,
    model: CostModel,
    decoder: Decoder,
    scheme: ComponentScheme | None = None,
) -> dict[str, Any]:
    """Measured times of one graph-mode point.

    `run` is the point's record written by the bench loop (step times, windows, engine settings);
    `graph_kernels` the kernels of its profiled window; `eager_kernels` those of the eager run that
    labels them; `routing` its expert histogram. Returns a JSON-serialisable record.
    """
    from roofscope.core.structure import Structure

    scheme = scheme or scheme_for(model)
    B, C = run["B"], run["C"]
    fp8 = str((run.get("engine") or {}).get("quantization")) == "fp8" or (
        isinstance(model, Structure) and model.fp8_checkpoint
    )
    ctx = run["ctx_window"]
    context_mid = 0.5 * (
        ctx[0] + ctx[1]
    )  # the rooflines use the context at the windows' middle
    n_p, n_t = run["profiled"]["steps"], run["timed"]["steps"]
    # a pass longer than 3x the window's median is a host stall: count it as the median
    dts = run["timed"]["step_s"]
    m_dt = float(np.median(dts))
    t_timed_raw = (
        run["timed"]["wall_s"] - sum(x - m_dt for x in dts if x > 3 * m_dt)
    ) / n_t
    t_profiled = run["profiled"]["wall_s"] / n_p
    kernels = [k for k in graph_kernels if k.step >= 0]
    labeler = Labeler(eager_kernels, model)
    comp: dict[str, float] = defaultdict(float)
    labels: dict[str, float] = defaultdict(float)
    by_step: dict[int, list[tr.Kernel]] = defaultdict(list)
    for k in kernels:
        by_step[k.step].append(k)
    instr = 0.0
    non_instr_kernels: list[tr.Kernel] = []
    step_comp: dict[int, dict[str, float]] = {}
    for s in sorted(by_step):
        step_kernels = by_step[s]
        per_step: dict[str, float] = defaultdict(float)
        for k, lab in zip(
            step_kernels, labeler.label_step(step_kernels), strict=True
        ):
            if lab == "instr":
                instr += k.dur * 1e-6
                continue
            non_instr_kernels.append(k)
            labels[lab] += k.dur * 1e-6
            comp[scheme.measured_of(lab)] += k.dur * 1e-6
            per_step[scheme.measured_of(lab)] += k.dur * 1e-6
        step_comp[s] = per_step
    busy_all = tr.busy_time(kernels) * 1e-6 / n_p
    busy = tr.busy_time(non_instr_kernels) * 1e-6 / n_p
    instr /= n_p
    # Extra GPU wall time added by instrumentation (equals `instr` when
    # instrumentation does not overlap model kernels, less when concurrent).
    instr_net = min(instr, max(0.0, busy_all - busy))
    for d in (comp, labels):
        for key in d:
            d[key] /= n_p
    kernel_sum = sum(comp.values())
    if (
        kernel_sum > busy > 0
    ):  # kernels on concurrent streams overlap: scale to the busy time
        f = busy / kernel_sum
        for d in (comp, labels):
            for key in d:
                d[key] *= f
        for per_step in step_comp.values():
            for key in per_step:
                per_step[key] *= f
    t = (
        t_timed_raw - instr_net
    )  # production step without roofscope's routing kernels
    # Idle is the unprofiled step (window T) minus the kernels of window P: the profiler adds host
    # time, not kernel time. When the two windows route differently, the kernels of P can exceed
    # T's step; idle is then 0 and the excess is reported as idle_neg.
    idle = t - sum(v for key, v in comp.items() if key != "idle")
    comp["idle"] = max(0.0, idle)
    rs = routing_stats(routing) if routing is not None else {}
    # per pass of window P: distinct experts (mean over layers), expert and window-attention time (ms)
    moe_steps = []
    if rs:
        us = rs["U_per_step"]
        for i, s in enumerate(sorted(step_comp)):
            if i < len(us) and i < n_p:
                moe_steps.append(
                    [
                        us[i],
                        step_comp[s].get("experts", 0.0) * 1e3,
                        step_comp[s].get("attn_window", 0.0) * 1e3,
                    ]
                )
    u_timed = rs.get("U_T") if rs.get("U_T") is not None else rs.get("U_mean")
    w = cm.Work(
        B=B,
        b=run.get("canvas", cm.Work.b),
        S=run.get("denoise_steps", cm.Work.S),
    )
    canvas_tokens = B * (w.b if decoder.name == "td" else 1)
    return {
        "mode": run["mode"],
        "B": B,
        "C": C,
        "repeat": run.get("repeat", 0),
        "fixes": run.get("fixes", []),
        "running": run.get("running"),
        "partial": run.get("running") is not None and run["running"] < B,
        "fp8": fp8,
        "C_mid": context_mid,
        "t": t,
        "t_T_raw": t_timed_raw,
        "t_P": t_profiled,
        "profiler_overhead": t_profiled / t_timed_raw - 1,
        "instr": instr,
        "busy": busy,
        "comp": dict(comp),
        "labels": dict(labels),
        "t_P_eff": t_profiled - instr,
        "idle_neg": min(0.0, idle),
        "label_stats": {k: v * 1e-6 / n_p for k, v in labeler.stats.items()},
        "unmatched_frac": labeler.stats["unmatched_us"]
        / max(labeler.stats["total_us"], 1.0),
        "routing": rs,
        "U_meas": u_timed,
        "U_P": rs.get("U_P"),
        "U_theory": uniform_distinct_experts(model.E, model.k, canvas_tokens),
        "tokens_per_step": tokens_per_step(decoder, w),
        "ms_step_list": [x * 1e3 for x in run["timed"]["step_s"]],
        "clocks": run.get("clocks"),
        "engine": run.get("engine"),
        "moe_kernel_config": run.get("moe_kernel_config"),
        "kv_cache_tokens": run.get("kv_cache_tokens"),
        "moe_steps": moe_steps,
    }


@dataclass(frozen=True)
class KernelRow:
    """One kernel name under one label: its time and launches per step of window P."""

    component: str
    label: str
    name: str
    ms_per_step: float
    calls_per_step: float


def kernel_table(
    graph_kernels: Sequence[tr.Kernel],
    eager_kernels: Sequence[tr.Kernel] | None,
    model: CostModel,
    steps: int,
    scheme: ComponentScheme | None = None,
) -> list[KernelRow]:
    """The kernels of a graph-mode point, labelled as `measure_point` labels them, longest first.
    Shows what a component's time is made of (which kernels count as `outside`, for instance).
    """
    scheme = scheme or scheme_for(model)
    labeler = Labeler(eager_kernels, model)
    by_step: dict[int, list[tr.Kernel]] = defaultdict(list)
    for k in graph_kernels:
        if k.step >= 0:
            by_step[k.step].append(k)
    time_us: dict[tuple[str, str, str], float] = defaultdict(float)
    calls: dict[tuple[str, str, str], int] = defaultdict(int)
    for s in sorted(by_step):
        for k, lab in zip(
            by_step[s], labeler.label_step(by_step[s]), strict=True
        ):
            key = (
                scheme.measured_of(lab) if lab != "instr" else "instr",
                lab,
                k.name,
            )
            time_us[key] += k.dur
            calls[key] += 1
    rows = [
        KernelRow(
            c, lab, name, us * 1e-3 / steps, calls[(c, lab, name)] / steps
        )
        for (c, lab, name), us in time_us.items()
    ]
    return sorted(rows, key=lambda r: -r.ms_per_step)


def measure_eager_point(
    run: Mapping[str, Any], routing: RoutingWindows | None
) -> dict[str, Any]:
    """An eager run is a labelling reference; only its step time and routing are recorded."""
    return {
        "mode": run["mode"],
        "B": run["B"],
        "C": run["C"],
        "repeat": run.get("repeat", 0),
        "eager": True,
        "fixes": run.get("fixes", []),
        "t": run["timed"]["wall_s"] / run["timed"]["steps"],
        "routing": routing_stats(routing) if routing is not None else {},
    }


# ----------------------------------------------------------------------------- aggregation over repeats


def _median(xs: Sequence[float | None]) -> float | None:
    vals = [
        x
        for x in xs
        if x is not None and (not isinstance(x, float) or math.isfinite(x))
    ]
    return float(np.median(vals)) if vals else None


def aggregate(
    records: Sequence[Mapping[str, Any]],
    config: str,
    scheme: ComponentScheme = BOOK,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Median and range over repeats of one configuration, per (B, C). Eager runs and points
    where not every request was decoding (`partial`) are left out. Each quantity is the median
    of its own repeats.
    """
    groups: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        if (
            r.get("config") == config
            and not r.get("eager")
            and not r.get("partial")
        ):
            groups[(r["B"], r["C"])].append(r)
    out = {}
    for key, rs in groups.items():
        ts = [r["t"] for r in rs]
        finite_ts = [
            float(x) for x in ts if x is not None and math.isfinite(float(x))
        ]
        out[key] = {
            "n": len(rs),
            "t": _median(ts),
            "t_min": min(finite_ts) if finite_ts else None,
            "t_max": max(finite_ts) if finite_ts else None,
            "U_meas": _median([r.get("U_meas") for r in rs]),
            "U_meas_all": [r.get("U_meas") for r in rs],
            "U_theory": rs[0]["U_theory"],
            "C_mid": _median([r["C_mid"] for r in rs]),
            "comp": {
                c: _median([r["comp"].get(c, 0.0) for r in rs])
                for c in scheme.measured
            },
            "t_P_eff": _median([r.get("t_P_eff") for r in rs]),
            "U_P": _median([r.get("U_P") for r in rs]),
            "tokens_per_step": rs[0]["tokens_per_step"],
            "U_per_layer": (
                np.mean(
                    [
                        r["routing"]["U_per_layer"]
                        for r in rs
                        if r.get("routing")
                    ],
                    0,
                ).tolist()
                if any(r.get("routing") for r in rs)
                else None
            ),
            "unmatched_frac": _median([r["unmatched_frac"] for r in rs]),
            "instr": _median([r["instr"] for r in rs]),
            "profiler_overhead": _median([r["profiler_overhead"] for r in rs]),
            "text_like": _median([r.get("text_like") for r in rs]),
            "text_like_all": [r.get("text_like") for r in rs],
        }
    return out


# ----------------------------------------------------------------------------- stage 2: account


@dataclass(frozen=True)
class AccountingInputs:
    """What turns measured times into efficiencies: the model and decoder for the cost model, the
    ceilings, the weight and KV-cache precisions and the target efficiencies eta*_c. With an FP8
    KV cache the attention bytes halve; the attention compute ceiling stays the BF16 one.
    """

    model: CostModel
    decoder: Decoder
    ceilings: Ceilings
    fp8_weights: bool  # linear-layer GEMMs on FP8 tensor cores (online FP8, or an FP8 checkpoint)
    targets: Mapping[str, float] | None = None
    scheme: ComponentScheme = BOOK
    kv_fp8: bool = False
    work: cm.Work = field(
        default_factory=cm.Work
    )  # TD's canvas b and denoising passes S; B is set per point


def account_point(
    batch: int, point: Mapping[str, Any], inputs: AccountingInputs
) -> dict[str, Any]:
    """The accounting of one aggregated point (an `aggregate` entry)."""
    ceil, scheme = inputs.ceilings, inputs.scheme
    classes = scheme.cost_classes()
    timed = step_cost(
        inputs.model,
        inputs.decoder,
        batch,
        point["C_mid"],
        distinct_experts=point["U_meas"],
        fp8_weights=inputs.fp8_weights,
        kv_fp8=inputs.kv_fp8,
        classes=classes,
        work=inputs.work,
    )
    raw_u_p = point.get("U_P")
    u_profiled = (
        float(raw_u_p)
        if raw_u_p is not None and math.isfinite(float(raw_u_p))
        else point["U_meas"]
    )
    profiled = step_cost(
        inputs.model,
        inputs.decoder,
        batch,
        point["C_mid"],
        distinct_experts=u_profiled,
        fp8_weights=inputs.fp8_weights,
        kv_fp8=inputs.kv_fp8,
        classes=classes,
        work=inputs.work,
    )
    out: dict[str, Any] = {
        "t": point["t"],
        "comp": {},
        "U": point["U_meas"],
        "U_P": u_profiled,
    }
    step_roofline = 0.0
    for name, (measured, cls) in scheme.accounted.items():
        pi = ceil.pi(cls, inputs.fp8_weights)
        roof_timed = max(timed.flops[cls] / pi, timed.bytes[cls] / ceil.beta)
        F, Q = profiled.flops[cls], profiled.bytes[cls]
        roof = max(F / pi, Q / ceil.beta)
        t_c = sum((point["comp"].get(k) or 0.0) for k in measured)
        target = (inputs.targets or {}).get(name, DEFAULT_TARGET_EFFICIENCY)
        if F == 0.0 and Q == 0.0:
            bound = "none"
        else:
            bound = "compute" if F / pi >= Q / ceil.beta else "memory"
        out["comp"][name] = {
            "t": t_c,
            "roof": roof,
            "eta": roof / t_c if t_c > 0 else None,
            "bound": bound,
            "target": roof / target,
            "recoverable": max(0.0, t_c - roof / target),
            "F": F,
            "Q": Q,
        }
        step_roofline += roof_timed
    for name in scheme.overheads:
        t_c = point["comp"].get(name) or 0.0
        out["comp"][name] = {
            "t": t_c,
            "roof": 0.0,
            "eta": None,
            "target": 0.0,
            "recoverable": t_c,
        }
    out["roof"] = step_roofline
    out["eta"] = step_roofline / point["t"] if point["t"] > 0 else None
    kernel_time = sum(out["comp"][c]["t"] for c in scheme.accounted)
    out["eta_kernels"] = (
        sum(out["comp"][c]["roof"] for c in scheme.accounted) / kernel_time
        if kernel_time > 0
        else None
    )
    return out


def account_grid(
    points: Mapping[str, Mapping[str, Any]], inputs: AccountingInputs
) -> dict[str, Any]:
    """The accounting of every point of a grid {"B,C": aggregate}.

    Points without a valid step time, or MoE points without a measured expert
    count, are skipped. Dense models (E == 0) default U_meas and U_P to 0.0.
    """
    out: dict[str, Any] = {}
    for key, p in points.items():
        if p.get("t") is None or p["t"] <= 0:
            continue
        if p.get("U_meas") is None:
            if inputs.model.E > 0:
                continue
            p = {**p, "U_meas": 0.0, "U_P": 0.0}
        out[key] = account_point(int(key.split(",")[0]), p, inputs)
    return out


def load_point_files(directory: Path) -> list[tuple[dict[str, Any], Path]]:
    """The per-point records (`B*_C*_r*.json`) the bench loop wrote in one run directory."""
    import json

    return [
        (json.loads(f.read_text()), f)
        for f in sorted(directory.glob("B*_C*_r*.json"))
    ]
