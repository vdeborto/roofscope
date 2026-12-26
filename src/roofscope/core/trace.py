"""Parse a torch.profiler (Kineto) Chrome trace into labelled GPU kernels.

Each GPU kernel (or memcpy/memset) is matched to the CPU launch that issued it through the
`correlation` id, and the launch is attributed to the innermost ``rs:`` range open on its
thread at that moment. Ranges named ``rs:step#<i>`` delimit engine steps. Kernels launched
inside a CUDA graph share the graph launch's correlation id and inherit its range.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GEMM_RE = re.compile(
    r"gemm|nvjet|cutlass|xmma|cublas|matmul|_mm_|sm\d+_.*tensorop|wgmma", re.I
)
GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
LAUNCH_CATS = {"cuda_runtime", "cuda_driver"}
RANGE_RE = re.compile(r"^rs:(?P<label>[a-z_]+)@(?P<layer>-?\d+)#(?P<inv>\d+)$")
STEP_RE = re.compile(r"^rs:step#(?P<step>\d+)$")


@dataclass
class Kernel:
    """One GPU kernel or memory operation extracted from a Kineto trace."""

    name: str
    ts: float  # us
    dur: float  # us
    cat: str
    label: str  # innermost rs: label, 'step' if only inside a step range, 'none' otherwise
    layer: int
    inv: int  # invocation id of the innermost labelled range (0: none)
    step: int  # engine step index (-1: outside any step range)
    grid: tuple
    block: tuple
    instr: bool  # launched by the instrumentation itself

    @property
    def is_gemm(self) -> bool:
        """Whether the kernel name matches a known GEMM pattern."""
        return bool(GEMM_RE.search(self.name))


def load_events(path: Path) -> list[dict[str, Any]]:
    """Load raw trace events from a plain or gzipped Chrome trace JSON file."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def parse(path: Path) -> list[Kernel]:
    """Parse a Chrome trace file into time-ordered labelled GPU kernels."""
    ev = load_events(path)
    # Key ranges and launches by (pid, tid) so multi-process traces never collide.
    ranges: dict[tuple[Any, Any], list[tuple[float, float, int, str]]] = (
        defaultdict(list)
    )
    launches: dict[tuple[Any, Any], list[tuple[float, int]]] = defaultdict(list)
    gpu: list[dict[str, Any]] = []
    for idx, e in enumerate(ev):
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        name = e.get("name", "")
        key = (e.get("pid"), e.get("tid"))
        if cat == "user_annotation" and name.startswith("rs:"):
            # Keep step/instr outermost if two ranges share exact timestamps.
            rank = (
                0 if STEP_RE.match(name) else (1 if name == "rs:instr" else 2)
            )
            ranges[key].append(
                (e["ts"], e["ts"] + e.get("dur", 0), rank * len(ev) + idx, name)
            )
        elif cat in LAUNCH_CATS:
            c = (e.get("args") or {}).get("correlation")
            if c is not None:
                launches[key].append((e["ts"], c))
        elif cat in GPU_CATS:
            gpu.append(e)

    # correlation id -> enclosing range names (outermost first)
    corr_ctx: dict[int, list[str]] = {}
    for key, ls in launches.items():
        rs = sorted(ranges.get(key, []), key=lambda r: (r[0], -r[1], r[2]))
        ls.sort()
        stack: list[tuple[float, float, int, str]] = []
        i = 0
        for ts, c in ls:
            while i < len(rs) and rs[i][0] <= ts:
                while stack and stack[-1][1] < rs[i][0]:
                    stack.pop()
                stack.append(rs[i])
                i += 1
            while stack and stack[-1][1] < ts:
                stack.pop()
            corr_ctx[c] = [s[3] for s in stack if s[0] <= ts <= s[1]]

    out: list[Kernel] = []
    for e in gpu:
        a = e.get("args") or {}
        correlation = a.get("correlation")
        ctx = corr_ctx.get(correlation, []) if correlation is not None else []
        step = -1
        label, layer, inv, instr = "none", -1, 0, False
        for nm in ctx:
            ms = STEP_RE.match(nm)
            if ms:
                step = int(ms["step"])
                if label == "none":
                    label = "step"
                continue
            if nm == "rs:instr":
                instr = True
                continue
            mr = RANGE_RE.match(nm)
            if mr:
                label, layer, inv = (
                    mr["label"],
                    int(mr["layer"]),
                    int(mr["inv"]),
                )
        cat = e.get("cat", "")
        nm = e.get("name", "")
        if cat == "gpu_memcpy":
            nm = "memcpy:" + nm
        elif cat == "gpu_memset":
            nm = "memset:" + nm
        out.append(
            Kernel(
                nm,
                float(e["ts"]),
                float(e.get("dur", 0.0)),
                cat,
                label,
                layer,
                inv,
                step,
                tuple(a.get("grid", ()) or ()),
                tuple(a.get("block", ()) or ()),
                instr,
            )
        )
    out.sort(key=lambda k: k.ts)
    return out


def busy_time(kernels: list[Kernel]) -> float:
    """Union of kernel intervals (us): time the GPU had at least one kernel running."""
    if not kernels:
        return 0.0
    # Shift by the earliest timestamp so epoch-scale `ts` (~1e15 us) does not
    # lose precision when computing `ts + dur` and `cur_end - cur_start`.
    t0 = min(k.ts for k in kernels)
    intervals = sorted((k.ts - t0, (k.ts - t0) + k.dur) for k in kernels)
    total = 0.0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start > cur_end:  # a gap: close the current union
            total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    return total + cur_end - cur_start
