"""Analyse measured runs: from run directories to one record per point (stage 1 of the accounting).

The bench loop writes one directory per engine run (`<name>_graph`, `<name>_eager`, ...) with, per
point, a JSON record, a profiler trace, a routing histogram and the generated tokens. `analyze`
reads every run directory under a root and returns one record per point
(`roofscope.core.accounting.measure_point`):

- a graph-mode point is labelled through an eager trace (`eager_reference`): same decoder and
  weight precision, preferring the run named like the graph run and the same (B, C), else the
  nearest point in log2(B) + log2(C);
- an eager point contributes its step time and routing only.

    python -m roofscope.analyze RUNS_DIR [EXTRA_EAGER_DIR ...]   ->  RUNS_DIR/analysis.json
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roofscope.core import trace as tr
from roofscope.core.accounting import (
    load_point_files,
    measure_eager_point,
    measure_point,
)
from roofscope.core.decoders import CostModel, Decoder
from roofscope.core.routing import RoutingWindows
from roofscope.core.textcheck import text_like_share

log = logging.getLogger("roofscope.analyze")

ModelResolver = Callable[[str, str], tuple[CostModel, Decoder]]


def _quantization(run: dict[str, Any]) -> str:
    q = (run.get("engine") or {}).get("quantization")
    return "none" if q in (None, "", "None") else str(q)


def _kv_cache_dtype(run: dict[str, Any]) -> str:
    kv = (run.get("engine") or {}).get("kv_cache_dtype")
    return "auto" if kv in (None, "", "None") else str(kv)


def _engine_name(run: dict[str, Any]) -> str:
    return str(run.get("engine_name") or "vllm")


def _companion(record_file: Path, suffix: str) -> Path:
    """`B1_C1024_r0.json` -> `B1_C1024_r0<suffix>` (trace, routing histogram)."""
    return Path(str(record_file)[: -len(".json")] + suffix)


@dataclass(frozen=True)
class EagerCandidate:
    """Indexed eager-mode run point eligible to label a graph trace."""

    run_name: str
    model: str
    mode: str
    engine_name: str
    B: int
    C: int
    quantization: str
    kv_cache_dtype: str
    fixes: frozenset[str]
    trace: Path


def index_eager_runs(run_dirs: dict[str, Path]) -> list[EagerCandidate]:
    """Every eager point (`run.get('eager') is True`) with a trace under `run_dirs`."""
    out = []
    for name, d in run_dirs.items():
        for f in sorted(d.glob("B*_C*_r*.json")):
            trace = _companion(f, ".trace.json.gz")
            if not trace.exists():
                continue
            run = json.loads(f.read_text())
            if not run.get("eager"):
                continue
            out.append(
                EagerCandidate(
                    run_name=name,
                    model=str(run.get("model", "")),
                    mode=str(run["mode"]),
                    engine_name=_engine_name(run),
                    B=int(run["B"]),
                    C=int(run["C"]),
                    quantization=_quantization(run),
                    kv_cache_dtype=_kv_cache_dtype(run),
                    fixes=frozenset(run.get("fixes") or ()),
                    trace=trace,
                )
            )
    return out


def eager_reference(
    candidates: Iterable[EagerCandidate],
    graph_run: dict[str, Any],
    graph_name: str,
    preferred: str | None = None,
) -> Path | None:
    """The eager trace that labels a graph point.

    Filters strictly by model, decoder mode, engine, weight quantization, and
    KV-cache dtype; then selects the nearest point in `log2(B) + log2(C)` with
    small penalties for differing plugins or run directory names.
    """
    want = preferred or graph_name.replace("_graph", "_eager")
    g_model = str(graph_run.get("model", ""))
    g_mode = str(graph_run["mode"])
    g_engine = _engine_name(graph_run)
    g_quant = _quantization(graph_run)
    g_kv = _kv_cache_dtype(graph_run)
    g_fixes = frozenset(graph_run.get("fixes") or ())
    scored = []
    for c in candidates:
        if (
            c.model != g_model
            or c.mode != g_mode
            or c.engine_name != g_engine
            or c.quantization != g_quant
            or c.kv_cache_dtype != g_kv
        ):
            continue
        distance = abs(math.log2(c.B / graph_run["B"])) + abs(
            math.log2(c.C / graph_run["C"])
        )
        same_sampler = ("sampler" in c.fixes) == ("sampler" in g_fixes)
        same_fixes = c.fixes == g_fixes
        penalty = (
            (0.0 if same_sampler else 0.5)
            + (0.0 if same_fixes else 0.1)
            + (0.0 if c.run_name == want else 0.25)
        )
        scored.append((distance + penalty, str(c.trace), c.trace))
    return min(scored)[2] if scored else None


def _gpu_name(run_dir: Path, repeat: int) -> str | None:
    """The GPU an engine run ran on, from its `engine_r<repeat>.json` (None if not recorded)."""
    engine = run_dir / f"engine_r{repeat}.json"
    if not engine.exists():
        return None
    return (json.loads(engine.read_text()).get("gpu") or {}).get("name")


def _text_like(run: dict[str, Any], tokens_file: Path) -> float | None:
    """Share of the measured windows' chunks that look like text (`roofscope.core.textcheck`)."""
    if not tokens_file.exists():
        return None
    import numpy as np

    per_request = run["profiled"]["tokens"] + run["timed"]["tokens"]
    with np.load(tokens_file) as z:
        arrays = [z[k] for k in z.files]
    return text_like_share(arrays, run["mode"], per_request // max(run["B"], 1))


def analyze(
    root: Path,
    resolve: ModelResolver,
    extra_eager_roots: Iterable[Path] = (),
    eager_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One record per point of every run directory under `root`; each record names its run
    directory (`config`) and, for graph points, the eager trace that labelled it (`eager_ref`).
    """
    dirs = {p.name: p for p in sorted(root.iterdir()) if p.is_dir()}
    search_dirs: dict[str, Path] = dict(dirs)
    for extra in extra_eager_roots:
        for p in sorted(Path(extra).iterdir()):
            if p.is_dir():
                search_dirs.setdefault(p.name, p)
    candidates = index_eager_runs(search_dirs)
    eager_cache: dict[Path, list[tr.Kernel]] = {}
    model_cache: dict[tuple[str, str], tuple[CostModel, Decoder]] = {}
    gpu_cache: dict[tuple[Path, int], str | None] = {}
    records = []
    for name, d in dirs.items():
        for run, f in load_point_files(d):
            routing_file = _companion(f, ".routing.npz")
            routing = (
                RoutingWindows.load(routing_file)
                if routing_file.exists()
                else None
            )
            if run.get("eager"):
                rec = measure_eager_point(run, routing)
            else:
                trace_path = _companion(f, ".trace.json.gz")
                if not trace_path.exists():
                    log.warning(
                        "skipping %s: missing trace %s", f.name, trace_path
                    )
                    continue
                mkey = (run["model"], run["mode"])
                if mkey not in model_cache:
                    model_cache[mkey] = resolve(run["model"], run["mode"])
                model, decoder = model_cache[mkey]
                ref = eager_reference(
                    candidates, run, name, (eager_map or {}).get(name)
                )
                eager_kernels = None
                if ref is not None:
                    if ref not in eager_cache:
                        eager_cache[ref] = tr.parse(ref)
                    eager_kernels = eager_cache[ref]
                rec = measure_point(
                    run,
                    tr.parse(trace_path),
                    eager_kernels,
                    routing,
                    model,
                    decoder,
                )
                rec["text_like"] = _text_like(run, _companion(f, ".tokens.npz"))
                rec["eager_ref"] = (
                    f"{ref.parent.name}/{ref.name.split('.')[0]}"
                    if ref is not None
                    else None
                )
                rec["eager_ref_path"] = str(ref) if ref is not None else None
            rec["config"] = name
            gkey = (d, int(run.get("repeat", 0)))
            if gkey not in gpu_cache:
                gpu_cache[gkey] = _gpu_name(d, gkey[1])
            rec["gpu"] = gpu_cache[gkey]
            records.append(rec)
            log.info(
                "%s B%d C%d r%d: t=%.2f ms",
                name,
                run["B"],
                run["C"],
                run.get("repeat", 0),
                1e3 * rec["t"],
            )
    return records


def _finite(x: Any) -> Any:
    """`x` with every NaN or infinite float replaced by None, recursively."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def write_records(records: list[dict[str, Any]], path: Path) -> None:
    """Strict JSON: non-finite floats are written as null."""
    path.write_text(json.dumps(_finite(records), allow_nan=False))


def main() -> None:
    """Analyze run directories from CLI arguments and write analysis.json."""
    import sys

    from roofscope.models import resolve

    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python -m roofscope.analyze RUNS_DIR [EXTRA_EAGER_DIR ...]"
        )
    logging.basicConfig(level=logging.INFO, format="[analyze] %(message)s")
    root = Path(sys.argv[1])
    records = analyze(root, resolve, [Path(x) for x in sys.argv[2:]])
    out = root / "analysis.json"
    write_records(records, out)
    print(f"wrote {out} ({len(records)} records)")


if __name__ == "__main__":
    main()
