"""Nsight Compute integration: hardware DRAM byte counts per kernel.

The bench loop with `ncu_steps > 0` (`roofscope.engine.vllm.bench`) ends each point with that many
steps bracketed by cudaProfilerStart/Stop, after a spin kernel that separates the points, so one
Nsight log covers every point of a run. The Modal entry point `ncu` runs the bench under

    ncu --clock-control none --profile-from-start off --csv --page raw \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum \
        --log-file ncu.csv python -m roofscope.engine.vllm.bench RUN_CONFIG

(`--clock-control none` is required on Modal, where the container cannot lock clocks).
ncu flushes the L2 before every kernel by default, so its byte counts are what each kernel
needs from DRAM on its own, and its durations are those of kernels run one at a time.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roofscope.core.costmodel import Work
    from roofscope.core.decoders import CostModel, Decoder

METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
)
NCU_FLAGS = [
    "--clock-control",
    "none",
    "--profile-from-start",
    "off",
    "--csv",
    "--page",
    "raw",
    "--metrics",
    ",".join(METRICS),
]
SPIN = "spin_kernel"
UNIT = {
    "byte": 1,
    "Kbyte": 1e3,
    "Mbyte": 1e6,
    "Gbyte": 1e9,
    "ns": 1e-9,
    "us": 1e-6,
    "ms": 1e-3,
    "nsecond": 1e-9,
    "usecond": 1e-6,
    "msecond": 1e-3,
    "second": 1.0,
}


@dataclass
class NcuKernel:
    """One Nsight Compute kernel row: launch grid, duration, and DRAM bytes."""

    name: str
    grid: tuple
    block: tuple
    t: float  # s
    read: float  # bytes
    write: float  # bytes


def _tuple(s: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", s))


def parse(path: Path) -> list[list[NcuKernel]]:
    """Kernels of each measurement window, in launch order (split at the spin kernels)."""
    lines = [
        ln
        for ln in Path(path).read_text(errors="replace").splitlines()
        if ln.startswith('"')
    ]
    if not lines:
        return []
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if len(rows) < 2:
        return []
    head, units, data = rows[0], rows[1], rows[2:]
    ix = {h: i for i, h in enumerate(head)}
    windows: list[list[NcuKernel]] = []
    for r in data:
        if len(r) <= ix["Kernel Name"]:
            continue
        name = r[ix["Kernel Name"]]
        if name == "Kernel Name":  # repeated CSV header
            continue
        if not name and r[ix[METRICS[0]]] in UNIT:  # repeated CSV units row
            units = r
            continue
        if SPIN in name:
            windows.append([])
            continue
        if not windows:
            windows.append([])

        def val(m: str, r: list[str] = r, u: list[str] = units) -> float:
            v, unit = r[ix[m]].replace(",", "").strip(), u[ix[m]].strip()
            if unit not in UNIT:
                raise ValueError(f"{path}: unknown unit {unit!r} of {m}")
            if v.lower() in (
                "",
                "n/a",
            ):  # Nsight writes no value for a kernel it could not profile
                return 0.0
            return float(v) * UNIT[unit]

        windows[-1].append(
            NcuKernel(
                name,
                _tuple(r[ix["Grid Size"]]),
                _tuple(r[ix["Block Size"]]),
                val(METRICS[0]),
                val(METRICS[1]),
                val(METRICS[2]),
            )
        )
    return windows


_QUALIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*::")


def comparable_name(name: str) -> str:
    """A kernel name as both tools can agree on it. Nsight Compute drops some namespaces that the
    torch profiler keeps (`native::` for `at::native::`, `c3x::` for `vllm::c3x::`), writes `>>`
    where the profiler writes `> >`, and shortens long template argument lists; so namespace
    qualifiers and spaces are removed on both sides and the first 120 characters compared (the
    launch shape, also matched, separates what this leaves equal).
    """
    return re.sub(r"\s+", "", _QUALIFIER.sub("", name))[:120]


def component_bytes(
    windows: list[list[NcuKernel]],
    eager_kernels: list,
    model: CostModel,
    steps: int = 1,
) -> list[dict[str, float]]:
    """DRAM bytes (read + written) per measured component and per step.

    Each element of `windows` is expected to be one step (separated by a spin
    kernel). If `steps > 1` and `len(windows)` is a multiple of `steps`,
    consecutive `steps` windows are labelled individually and averaged per step
    so occurrence-order matching in `Labeler.label_step` stays exact.
    Instrumentation kernels (`label == "instr"`) are excluded.
    """
    from dataclasses import replace

    from roofscope.core.components import scheme_for
    from roofscope.core.labels import Labeler
    from roofscope.core.trace import Kernel

    labeler = Labeler(
        [replace(k, name=comparable_name(k.name)) for k in eager_kernels], model
    )
    scheme = scheme_for(model)
    if steps > 1 and len(windows) % steps == 0:
        grouped = [
            windows[i : i + steps] for i in range(0, len(windows), steps)
        ]
    else:
        grouped = [[w] for w in windows]
    out = []
    for point_windows in grouped:
        per_component: dict[str, float] = {}
        denom = (
            float(steps)
            if len(point_windows) == 1
            else float(len(point_windows))
        )
        for step_window in point_windows:
            kernels = [
                Kernel(
                    comparable_name(k.name),
                    0.0,
                    k.t * 1e6,
                    "kernel",
                    "step",
                    -1,
                    0,
                    0,
                    k.grid,
                    k.block,
                    False,
                )
                for k in step_window
            ]
            for raw, label in zip(
                step_window, labeler.label_step(kernels), strict=True
            ):
                if label == "instr":
                    continue
                component = scheme.measured_of(label)
                per_component[component] = (
                    per_component.get(component, 0.0)
                    + (raw.read + raw.write) / denom
                )
        out.append(per_component)
    return out


@dataclass(frozen=True)
class ByteCheck:
    """DRAM bytes per step of one accounted component at one point: Nsight Compute and the model."""

    B: int
    C: int
    component: str
    ncu_bytes: float
    model_bytes: float

    @property
    def ratio(self) -> float | None:
        """Return ncu_bytes / model_bytes, or None when model_bytes is zero."""
        return self.ncu_bytes / self.model_bytes if self.model_bytes else None


def check_against_cost_model(
    run_dir: Path,
    eager_dir: Path,
    model: CostModel,
    decoder: Decoder,
    fp8_weights: bool,
    kv_fp8: bool = False,
    work: Work | None = None,
) -> list[ByteCheck]:
    """Per point of an `ncu` run directory: DRAM bytes per step of each accounted component, from
    Nsight Compute and from the cost model at the point's measured routing and context.

    Nsight Compute and the torch profiler both trace through CUPTI, and under Nsight Compute the
    profiler records no kernel; the labels therefore come from the eager reference run of the same
    point (`eager_dir`), whose kernels are the same launches in the same order. The Nsight windows
    are in measurement order, which is the order of `points` in the run's `run_config.json`.
    """
    import json

    from roofscope.core import trace as tr
    from roofscope.core.components import scheme_for
    from roofscope.core.decoders import step_cost
    from roofscope.core.routing import RoutingWindows, routing_stats

    windows = parse(run_dir / "ncu.csv")
    scheme = scheme_for(model)
    rows: list[ByteCheck] = []
    run_config = json.loads((run_dir / "run_config.json").read_text())
    points = [tuple(p) for p in run_config["points"]]
    steps = int(run_config.get("ncu_steps") or 1)
    if len(windows) == len(points) * steps:
        per_point_windows = [
            windows[i * steps : (i + 1) * steps] for i in range(len(points))
        ]
    elif len(windows) == len(points):
        if steps > 1:
            raise ValueError(
                f"{run_dir}: got 1 Nsight window per point for ncu_steps={steps}; "
                "re-run with per-step spin separators so kernel occurrence matching stays exact"
            )
        per_point_windows = [[w] for w in windows]
    else:
        raise ValueError(
            f"{run_dir}: {len(points)} points (steps={steps}) but {len(windows)} Nsight windows"
        )
    for i, (B, C) in enumerate(points):
        matches = sorted(run_dir.glob(f"B{B}_C{C}_r*.json"))
        if not matches:
            raise FileNotFoundError(f"{run_dir}: no B{B}_C{C}_r*.json record")
        f = matches[0]
        run = json.loads(f.read_text())
        stem = str(f)[: -len(".json")]
        eager = [
            k
            for k in tr.parse(eager_dir / (Path(stem).name + ".trace.json.gz"))
            if k.step >= 0
        ]
        measured = component_bytes(per_point_windows[i], eager, model, steps)[0]
        # The routing of the Nsight steps themselves when the bench recorded it, else the point's.
        routing_file = next(
            (
                p
                for p in (
                    Path(stem + ".ncu_routing.npz"),
                    Path(stem + ".routing.npz"),
                )
                if p.exists()
            ),
            Path(stem + ".routing.npz"),
        )
        U = (
            routing_stats(RoutingWindows.load(routing_file)).get("U_mean")
            if routing_file.exists()
            else None
        )
        if run.get("ncu_ctx") is not None:
            context = float(run["ncu_ctx"])
        else:
            # Nsight runs after window T.
            context = float(run["ctx_window"][1])
        cost = step_cost(
            model,
            decoder,
            run["B"],
            context,
            distinct_experts=U,
            fp8_weights=fp8_weights,
            kv_fp8=kv_fp8,
            classes=scheme.cost_classes(),
            work=work,
        )
        for name, (components, cls) in scheme.accounted.items():
            ncu_bytes = sum(measured.get(c, 0.0) for c in components)
            rows.append(
                ByteCheck(run["B"], run["C"], name, ncu_bytes, cost.bytes[cls])
            )
    return rows
