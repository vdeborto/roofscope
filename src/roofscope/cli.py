"""The `roofscope` command.

    roofscope predict CONFIG --batch B --context C
    roofscope run CONFIG [--backend local|modal]
    roofscope analyze RUNS_DIR [--extra-eager DIR ...]
    roofscope report RUNS_DIR --config CONFIG
    roofscope compare TD_REPORT AR_REPORT
    roofscope ncu-check NCU_RUN_DIR --config CONFIG --eager EAGER_DIR
    roofscope kernels RUNS_DIR --batch B --context C [--run NAME]

GPU work (`run`, and the `ceilings`, `inspect` and `selftest` entry points of the Modal backend) runs
either here, on this machine's GPU (`--backend local`, needs vLLM 0.28), or on Modal
(`--backend modal`, the default; see `roofscope.backends.modal_app`).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from roofscope.config import load_config


def _ceilings(path: str | None, gpu: str) -> Any:
    from roofscope.core.hardware import (
        DATASHEETS,
        Ceilings,
        ceilings_from_measurements,
        ceilings_from_sweep,
    )

    if path is None:
        logging.getLogger("roofscope").warning(
            "no measured ceilings given: using the %s datasheet", gpu
        )
        return Ceilings.from_datasheet(DATASHEETS[gpu])
    data = json.loads(Path(path).read_text())
    if "pi_bf16" in data:
        return Ceilings.from_dict(data)
    result = data.get("result", data)
    if not isinstance(result, dict):
        raise ValueError(
            f"{path}: ceilings file has no valid 'result' object (did the measurement fail?)"
        )
    if result.get("protocol") == "burst_sustained_v1" or "rows" in result:
        return ceilings_from_sweep(result["rows"])
    return ceilings_from_measurements(result, result.get("burst"))


def cmd_predict(a: argparse.Namespace) -> None:
    """Predict step roofline costs and memory fit for one batch/context."""
    from roofscope import evaluation
    from roofscope.core.components import scheme_for
    from roofscope.core.decoders import step_cost
    from roofscope.models import resolve
    from roofscope.planning import point_plan

    cfg = load_config(a.config)
    model, decoder = resolve(
        cfg.model.id,
        cfg.decoder.mode,
        revision=cfg.model.revision,
        weights=cfg.precision.weights,
    )
    ceilings = _ceilings(a.ceilings, cfg.hardware.gpu)
    f = evaluation.formats(cfg, model)
    fp8 = f.fp8_weights
    cost = step_cost(
        model,
        decoder,
        a.batch,
        a.context,
        distinct_experts=a.experts,
        fp8_weights=fp8,
        kv_fp8=f.kv_fp8,
        classes=scheme_for(model).cost_classes(),
        work=evaluation.work(cfg),
    )
    tau_ms = {
        c: 1e3
        * max(
            cost.flops[c] / ceilings.pi(c, fp8), cost.bytes[c] / ceilings.beta
        )
        for c in cost.flops
    }
    rows = {
        c: {"F": cost.flops[c], "Q": cost.bytes[c], "tau_ms": tau_ms[c]}
        for c in cost.flops
    }
    total = sum(tau_ms.values())
    plan = point_plan(cfg, model, a.batch, a.context)
    gib = 2**30
    print(
        json.dumps(
            {
                "model": model.name,
                "decoder": decoder.name,
                "B": a.batch,
                "C": a.context,
                "memory_GiB": {
                    "weights": plan.weights_bytes / gib,
                    "caches": plan.cache_bytes / gib,
                    "engine_share": plan.available_bytes / gib,
                    "fits": plan.fits,
                },
                "distinct_experts": cost.distinct_experts,
                "tokens_per_step": cost.tokens_per_step,
                "roofline_ms": total,
                "tokens_per_s_bound": cost.tokens_per_step / (total / 1e3),
                "classes": rows,
            },
            indent=1,
        )
    )


def cmd_run(a: argparse.Namespace) -> None:
    """Execute all feasible benchmark runs locally or on Modal."""
    cfg = load_config(a.config)
    backend = a.backend or cfg.hardware.backend
    if backend == "modal":
        app = Path(__file__).with_name("backends") / (
            "modal_sglang.py" if cfg.engine.name == "sglang" else "modal_app.py"
        )
        sys.exit(
            subprocess.call(
                ["modal", "run", f"{app}::run", "--config", str(a.config)]
            )
        )
    from roofscope.models import resolve
    from roofscope.planning import infeasible_points

    model, _ = resolve(
        cfg.model.id,
        cfg.decoder.mode,
        revision=cfg.model.revision,
        weights=cfg.precision.weights,
    )
    dropped = set(infeasible_points(cfg, model))
    for B, C in sorted(dropped):
        logging.getLogger("roofscope").warning(
            "skipping B=%d C=%d: weights and caches exceed the engine's memory",
            B,
            C,
        )
    out_root = Path(a.out) / cfg.name
    bench_mod = f"roofscope.engine.{cfg.engine.name}.bench"
    with tempfile.TemporaryDirectory(prefix="roofscope_run_") as tmp:
        for idx, r in enumerate(cfg.runs()):
            name = r.pop("name")
            r["points"] = [p for p in r["points"] if tuple(p) not in dropped]
            if not r["points"]:
                logging.getLogger("roofscope").warning(
                    "skipping %s: no feasible points left", name
                )
                continue
            # Run each engine repeat/eager run in its own process so GPU memory,
            # monkey-patches, and hooks never leak across runs.
            run_json = Path(tmp) / f"run_{idx}.json"
            run_json.write_text(json.dumps({**r, "out": str(out_root / name)}))
            subprocess.run(
                [sys.executable, "-m", bench_mod, str(run_json)], check=True
            )


def cmd_analyze(a: argparse.Namespace) -> None:
    """Analyze raw run directories and write per-point analysis.json."""
    from roofscope.analyze import analyze, write_records
    from roofscope.models import resolve

    root = Path(a.runs)
    extra = [Path(p) for p in (a.extra_eager or [])]
    records = analyze(root, resolve, extra_eager_roots=extra)
    write_records(records, root / "analysis.json")
    print(f"wrote {root / 'analysis.json'} ({len(records)} records)")


def cmd_report(a: argparse.Namespace) -> None:
    """Build report.json and report.md from analyzed run records."""
    from roofscope import evaluation
    from roofscope.core import report
    from roofscope.models import resolve

    cfg = load_config(a.config)
    root = Path(a.runs)
    records = json.loads((root / "analysis.json").read_text())
    run_name = f"{cfg.name}_graph"
    if not any(r.get("config") == run_name for r in records):
        logging.getLogger("roofscope").warning(
            "no records with config %r in %s", run_name, root / "analysis.json"
        )
    model, decoder = resolve(
        cfg.model.id,
        cfg.decoder.mode,
        revision=cfg.model.revision,
        weights=cfg.precision.weights,
    )
    rep = evaluation.build_report(
        cfg, records, model, decoder, _ceilings(a.ceilings, cfg.hardware.gpu)
    )
    (root / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    (root / "report.md").write_text(report.to_markdown(rep))
    print(f"wrote {root / 'report.json'} and report.md")


def cmd_ncu_check(a: argparse.Namespace) -> None:
    """Compare Nsight Compute DRAM bytes per component to the cost model."""
    from roofscope import evaluation
    from roofscope.measure.ncu import check_against_cost_model
    from roofscope.models import resolve

    cfg = load_config(a.config)
    model, decoder = resolve(
        cfg.model.id,
        cfg.decoder.mode,
        revision=cfg.model.revision,
        weights=cfg.precision.weights,
    )
    f = evaluation.formats(cfg, model)
    for row in check_against_cost_model(
        Path(a.run),
        Path(a.eager),
        model,
        decoder,
        f.fp8_weights,
        kv_fp8=f.kv_fp8,
        work=evaluation.work(cfg),
    ):
        ratio = "–" if row.ratio is None else f"{row.ratio:.3f}"
        print(
            f"B={row.B} C={row.C} {row.component:8s} ncu {row.ncu_bytes / 1e9:8.4f} GB  "
            f"model {row.model_bytes / 1e9:8.4f} GB  ratio {ratio}"
        )


def cmd_kernels(a: argparse.Namespace) -> None:
    """Print the longest-running GPU kernels for one analyzed point."""
    from roofscope.core import trace as tr
    from roofscope.core.accounting import kernel_table
    from roofscope.models import resolve

    root = Path(a.runs)
    records = json.loads((root / "analysis.json").read_text())
    rec = next(
        (
            r
            for r in records
            if not r.get("eager")
            and (a.run is None or r.get("config") == a.run)
            and r["B"] == a.batch
            and r["C"] == a.context
            and r.get("repeat", 0) == a.repeat
        ),
        None,
    )
    if rec is None:
        sys.exit(
            f"no graph point B={a.batch} C={a.context} r{a.repeat} in {root / 'analysis.json'}"
        )
    stem = root / rec["config"] / f"B{a.batch}_C{a.context}_r{a.repeat}"
    run = json.loads(stem.with_suffix(".json").read_text())
    eager_path: Path | None = None
    if rec.get("eager_ref_path") and Path(rec["eager_ref_path"]).exists():
        eager_path = Path(rec["eager_ref_path"])
    elif rec.get("eager_ref"):
        eager_path = root / f"{rec['eager_ref']}.trace.json.gz"
    eager = tr.parse(eager_path) if eager_path is not None else None
    model, _ = resolve(run["model"], run["mode"], revision=run.get("revision"))
    rows = kernel_table(
        tr.parse(Path(f"{stem}.trace.json.gz")),
        eager,
        model,
        run["profiled"]["steps"],
    )
    rows = [
        r for r in rows if a.component is None or r.component == a.component
    ][: a.top]
    print(
        f"{'component':10s} {'label':14s} {'ms/step':>8s} {'calls':>6s}  kernel"
    )
    for r in rows:
        print(
            f"{r.component:10s} {r.label:14s} {r.ms_per_step:8.4f} {r.calls_per_step:6.1f}  {r.name[:110]}"
        )


def cmd_compare(a: argparse.Namespace) -> None:
    """Compute TD-over-AR throughput gains from two report JSON files."""
    from roofscope.core.report import gains

    td, ar = (json.loads(Path(p).read_text()) for p in (a.td, a.ar))
    if (
        td.get("decoder")
        and ar.get("decoder")
        and td["decoder"] == "ar"
        and ar["decoder"] == "td"
    ):
        logging.getLogger("roofscope").warning(
            "compare arguments appear swapped: first is %r, second is %r",
            td["decoder"],
            ar["decoder"],
        )
    print(json.dumps(gains(td, ar), indent=1))


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the selected subcommand."""
    logging.basicConfig(level=logging.INFO, format="[roofscope] %(message)s")
    ap = argparse.ArgumentParser(
        prog="roofscope",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="cost-model roofline of one step")
    p.add_argument("config")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument(
        "--experts",
        type=float,
        default=None,
        help="distinct experts per layer (default: independent routing)",
    )
    p.add_argument(
        "--ceilings",
        default=None,
        help="measured ceilings (JSON); default: the datasheet",
    )
    p.set_defaults(fn=cmd_predict)
    r = sub.add_parser("run", help="measure every point of an evaluation")
    r.add_argument("config")
    r.add_argument(
        "--backend",
        choices=["modal", "local"],
        default=None,
        help="override hardware.backend from config",
    )
    r.add_argument("--out", default="runs", help="local backend: output root")
    r.set_defaults(fn=cmd_run)
    an = sub.add_parser("analyze", help="per-point records of a runs directory")
    an.add_argument("runs")
    an.add_argument(
        "--extra-eager",
        action="append",
        default=None,
        help="extra root directories to search for eager reference traces",
    )
    an.set_defaults(fn=cmd_analyze)
    rp = sub.add_parser("report", help="accounting report of a runs directory")
    rp.add_argument("runs")
    rp.add_argument("--config", required=True)
    rp.add_argument("--ceilings", default=None)
    rp.set_defaults(fn=cmd_report)
    n = sub.add_parser(
        "ncu-check",
        help="DRAM bytes per component: Nsight Compute against the cost model",
    )
    n.add_argument(
        "run", help="the run directory written by the Modal `ncu` entry point"
    )
    n.add_argument("--config", required=True)
    n.add_argument(
        "--eager",
        required=True,
        help="the eager reference run directory of the same points (labels)",
    )
    n.set_defaults(fn=cmd_ncu_check)
    k = sub.add_parser(
        "kernels", help="the kernels of one analysed point, longest first"
    )
    k.add_argument(
        "runs", help="a runs directory with analysis.json (`roofscope analyze`)"
    )
    k.add_argument("--batch", type=int, required=True)
    k.add_argument("--context", type=int, required=True)
    k.add_argument("--repeat", type=int, default=0)
    k.add_argument(
        "--run", default=None, help="config/run directory name in analysis.json"
    )
    k.add_argument(
        "--component",
        default=None,
        help="only this measured component (e.g. outside, dense)",
    )
    k.add_argument("--top", type=int, default=30)
    k.set_defaults(fn=cmd_kernels)
    c = sub.add_parser("compare", help="TD/AR gain from two reports")
    c.add_argument("td")
    c.add_argument("ar")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
