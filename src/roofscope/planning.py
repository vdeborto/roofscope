"""Before a run: which points of an evaluation fit in GPU memory.

A point (B, C) is measurable only when the B sequences decode together, so their caches must fit
next to the weights (`roofscope.core.memory`). A point that does not fit still runs: vLLM
prefills the sequences it can hold, the first ones decode and finish while the others wait, and
the bench records a `partial` point that the analysis leaves out, after a long prefill (about
10 minutes at B = 64, C = 16k on an H200). `roofscope run` therefore drops such points before
starting, and `roofscope predict` reports the memory of a point.

The tokens a sequence holds during the measurement are C plus the tokens generated up to the end
of the timed window: warm + profiled + timed steps for AR; for TD, the canvas the prefill step
already opens plus warm + profiled + timed canvases, of b positions each.
"""

from __future__ import annotations

from roofscope.config import EvalConfig
from roofscope.core import costmodel as cm
from roofscope.core import memory
from roofscope.core.hardware import DATASHEETS
from roofscope.core.hf_structure import structure_from_model
from roofscope.core.structure import Structure
from roofscope.engine.run_config import RunConfig
from roofscope.evaluation import opts


def generated_tokens(run: RunConfig) -> int:
    """Tokens a sequence generates up to the end of the timed window."""
    if run.mode == "td":
        return (
            1 + run.warm_canvases + run.profiled_canvases + run.timed_canvases
        ) * run.canvas
    return 1 + run.ar_warm_steps + run.ar_profiled_steps + run.ar_timed_steps


def _utilization(cfg: EvalConfig) -> float:
    if cfg.engine.name == "sglang" and "mem_fraction_static" in cfg.engine.args:
        return float(cfg.engine.args["mem_fraction_static"])
    return cfg.engine.gpu_memory_utilization


def point_plan(
    cfg: EvalConfig,
    structure: Structure | cm.Model,
    batch: int,
    context: int,
    *,
    _graph: RunConfig | None = None,
) -> memory.MemoryPlan:
    """Weights and caches of one point under the evaluation's formats, windows and GPU."""
    s = (
        structure
        if isinstance(structure, Structure)
        else structure_from_model(structure)
    )
    graph = _graph or RunConfig.from_dict({**cfg.runs()[0], "out": ""})
    return memory.plan(
        s,
        batch,
        context,
        generated_tokens(graph),
        opts(cfg, s),
        DATASHEETS[cfg.hardware.gpu].memory_bytes,
        _utilization(cfg),
    )


def infeasible_points(
    cfg: EvalConfig, structure: Structure | cm.Model
) -> list[tuple[int, int]]:
    """Points whose weights and caches exceed the engine's share of GPU memory."""
    graph = RunConfig.from_dict({**cfg.runs()[0], "out": ""})
    return [
        (B, C)
        for B, C in cfg.grid.expanded()
        if not point_plan(cfg, structure, B, C, _graph=graph).fits
    ]
