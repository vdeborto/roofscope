"""The report: roofline-based time accounting of every measured point, as JSON and Markdown.

For each point (batch B, context C) the report gives the step time t, the tokens per second, the
step efficiency eta, and per component its time t_c, roofline tau_c, efficiency eta_c, bound
(compute or memory) and recoverable time dt_c, with the two overheads (outside the
model, idle) that close the budget. It also gives the measured expert counts against independent
routing, and the quality of the attribution (unlabelled kernel time, profiler overhead).

`build` makes the report from per-point records; `to_markdown` renders it; `gains` compares a TD
report with an AR report of the same backbone.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from roofscope.core import costmodel as cm
from roofscope.core.accounting import AccountingInputs, account_point, aggregate
from roofscope.core.components import scheme_for
from roofscope.core.decoders import CostModel, Decoder
from roofscope.core.hardware import Ceilings

SCHEMA_VERSION = 1
log = logging.getLogger("roofscope.report")


def build(
    records: Sequence[Mapping[str, Any]],
    *,
    run_name: str,
    model: CostModel,
    decoder: Decoder,
    ceilings: Ceilings,
    fp8_weights: bool,
    kv_fp8: bool = False,
    work: cm.Work | None = None,
    targets: Mapping[str, float] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The report of one run directory (`run_name`, its graph-mode records). `work` gives TD's
    canvas and denoising passes (default: DiffusionGemma's 256 and 14).

    A point of a MoE model without a routing record cannot be accounted (its expert roofline needs
    the measured U); it is listed under `skipped` with the reason, and so is a point with no step
    time.
    """
    gpus = {
        str(r["gpu"])
        for r in records
        if r.get("config") == run_name and r.get("gpu")
    }
    if len(gpus) > 1:
        raise ValueError(
            f"{run_name}: repeats ran on different GPUs {sorted(gpus)}; rerun the odd ones"
        )
    scheme = scheme_for(model)
    inputs = AccountingInputs(
        model,
        decoder,
        ceilings,
        fp8_weights,
        targets,
        scheme,
        kv_fp8,
        work or cm.Work(),
    )
    points, skipped = [], []
    aggregated = aggregate(records, run_name, scheme)
    for r in (
        records
    ):  # points where every repeat was partial are left out of the accounting
        if (
            r.get("config") == run_name
            and not r.get("eager")
            and r.get("partial")
            and (r["B"], r["C"]) not in aggregated
            and not any(s["B"] == r["B"] and s["C"] == r["C"] for s in skipped)
        ):
            capacity = (
                f"; vLLM's KV cache held {r['kv_cache_tokens']:,} tokens"
                if r.get("kv_cache_tokens")
                else ""
            )
            skipped.append(
                {
                    "B": r["B"],
                    "C": r["C"],
                    "reason": (
                        f"only {r.get('running')} of {r['B']} requests decoding"
                        f" together{capacity}"
                    ),
                }
            )
    for (B, C), agg in sorted(
        aggregated.items(), key=lambda kv: (kv[0][1], kv[0][0])
    ):
        if agg.get("t") is None or agg["t"] <= 0:
            skipped.append({"B": B, "C": C, "reason": "no positive step time"})
            continue
        if agg.get("U_meas") is None and model.E > 0:
            skipped.append(
                {"B": B, "C": C, "reason": "MoE model without a routing record"}
            )
            log.warning(
                "B=%d C=%d skipped: MoE model without a routing record", B, C
            )
            continue
        if agg.get("U_meas") is None:  # a dense model has no routing
            agg = {**agg, "U_meas": 0.0, "U_P": 0.0}
        acc = account_point(B, agg, inputs)
        points.append(
            {
                "B": B,
                "C": C,
                "repeats": agg["n"],
                "t": agg["t"],
                "t_min": agg["t_min"],
                "t_max": agg["t_max"],
                "tokens_per_s": agg["tokens_per_step"] / agg["t"],
                "eta": acc["eta"],
                "roof": acc["roof"],
                "components": acc["comp"],
                "U": agg["U_meas"],
                "U_profiled": agg.get("U_P"),
                "U_uniform": agg["U_theory"],
                "unlabelled_fraction": agg["unmatched_frac"],
                "profiler_overhead": agg["profiler_overhead"],
                "text_like": agg.get("text_like"),
                "text_like_repeats": agg.get("text_like_all"),
                "context_mid": agg["C_mid"],
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "run": run_name,
        "model": model.name,
        "decoder": decoder.name,
        "fp8_weights": fp8_weights,
        "kv_fp8": kv_fp8,
        "ceilings": {**ceilings.as_dict(), "sources": dict(ceilings.sources)},
        "targets": dict(targets or {}),
        "meta": dict(meta or {}),
        "points": points,
        "skipped": skipped,
        "gpu": next(iter(gpus), None),
        # vLLM's fused-MoE tile configuration: a tuned file, or its default tile
        "moe_kernel_config": sorted(
            {
                m
                for r in records
                if r.get("config") == run_name
                for m in (r.get("moe_kernel_config") or [])
            }
        ),
    }


def gains(td: Mapping[str, Any], ar: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Throughput of TD over AR at the points both reports measured: measured, and at the roofline
    bound (the ratio of the two step rooflines' throughputs).
    """
    ar_points = {(p["B"], p["C"]): p for p in ar["points"]}
    out = []
    for p in td["points"]:
        q = ar_points.get((p["B"], p["C"]))
        if q is None:
            continue
        td_tps = p.get("tokens_per_s") or 0.0
        ar_tps = q.get("tokens_per_s") or 0.0
        td_roof = p.get("roof") or 0.0
        ar_roof = q.get("roof") or 0.0
        td_eta = p.get("eta")
        ar_eta = q.get("eta")
        td_tokens_per_step = td_tps * p["t"]
        ar_tokens_per_step = ar_tps * q["t"]
        measured = td_tps / ar_tps if ar_tps > 0 else None
        bound = (
            (td_tokens_per_step / td_roof) / (ar_tokens_per_step / ar_roof)
            if td_roof > 0 and ar_roof > 0 and ar_tokens_per_step > 0
            else None
        )
        eta_ratio = (
            td_eta / ar_eta
            if td_eta is not None and ar_eta is not None and ar_eta > 0
            else None
        )
        out.append(
            {
                "B": p["B"],
                "C": p["C"],
                "measured": measured,
                "bound": bound,
                "efficiency_ratio": eta_ratio,
            }
        )
    return out


# ----------------------------------------------------------------------------- Markdown


def _ms(x: float | None) -> str:
    return "–" if x is None else f"{1e3 * x:.2f}"


def _ratio(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}"


def repeats_disagree(point: Mapping[str, Any], tolerance: float = 0.25) -> bool:
    """Whether a slow repeat (a slower container, not slower kernels) may have moved the median:
    with two repeats when they differ by more than `tolerance`, with more when the median itself
    lies more than `tolerance` / 2 above the fastest repeat.
    """
    if point["repeats"] < 2:
        return False
    if point["repeats"] == 2:
        return point["t_max"] > (1 + tolerance) * point["t_min"]
    return point["t"] > (1 + tolerance / 2) * point["t_min"]


def to_markdown(report: Mapping[str, Any]) -> str:
    """Render a roofscope report dictionary as Markdown tables."""
    c = report["ceilings"]
    moe = any(p["U_uniform"] for p in report["points"])
    weights = "FP8" if report["fp8_weights"] else "BF16 or checkpoint-format"
    lines = [
        f"# roofscope report: {report['run']}",
        "",
        f"Model `{report['model']}`, decoder {report['decoder'].upper()}, "
        f"{weights} weights, {'FP8' if report.get('kv_fp8') else 'BF16'} KV cache.",
        *(
            [
                "",
                "vLLM's fused-MoE kernel: "
                + "; ".join(report["moe_kernel_config"])
                + ".",
            ]
            if report.get("moe_kernel_config")
            else []
        ),
        "",
        "Ceilings: "
        f"BF16 GEMM {c['pi_bf16'] / 1e12:,.0f} TFLOP/s, FP8 GEMM {c['pi_fp8'] / 1e12:,.0f} TFLOP/s, "
        f"attention {c['pi_attn'] / 1e12:,.0f} TFLOP/s, HBM {c['beta'] / 1e12:.2f} TB/s.",
        "",
        "## Steps",
        "",
        "Step time t (median over repeats), throughput, step efficiency eta = sum of the component "
        "rooflines over t"
        + (
            ", expert counts U (measured and under independent routing)"
            if moe
            else ""
        )
        + ", the share of kernel time no module label reached, and the share of measured windows that "
        "decode text.",
        "",
        "| B | C | t (ms) | tokens/s | eta |"
        + (" U | U uniform |" if moe else "")
        + " unlabelled | text-like |",
        "|--:|--:|--:|--:|--:|" + ("--:|--:|" if moe else "") + "--:|--:|",
    ]
    for p in report["points"]:
        text = (
            "–"
            if p.get("text_like") is None
            else f"{100 * p['text_like']:.0f}%"
        )
        experts = f" {p['U']:.1f} | {p['U_uniform']:.1f} |" if moe else ""
        lines.append(
            f"| {p['B']} | {p['C']:,} | {_ms(p['t'])} | {p['tokens_per_s']:,.0f} | {_ratio(p['eta'])} |"
            f"{experts} {100 * p['unlabelled_fraction']:.1f}% | {text} |"
        )
    for p in report["points"]:
        if repeats_disagree(p):
            lines.append(
                f"\nB = {p['B']}, C = {p['C']:,}: the repeats disagree (step time from {_ms(p['t_min'])} to "
                f"{_ms(p['t_max'])} ms, median {_ms(p['t'])} ms); run another repeat of the point."
            )
        shares = [x for x in p.get("text_like_repeats") or [] if x is not None]
        if shares and max(shares) - min(shares) > 0.5:
            lines.append(
                f"\nB = {p['B']}, C = {p['C']:,}: the repeats decoded text of different quality (text-like "
                + ", ".join(f"{100 * x:.0f}%" for x in shares)
                + ")"
                + (
                    "; degenerate text routes to fewer experts, so the step time differs between repeats."
                    if moe
                    else "."
                )
            )
    for sk in report.get("skipped", []):
        lines.append(
            f"\nNot accounted: B = {sk['B']}, C = {sk['C']:,} ({sk['reason']})."
        )
    lines += [
        "",
        "## Components",
        "",
        "Per component: measured time t_c, roofline tau_c, efficiency eta_c = tau_c / t_c, the bound, "
        "and the recoverable time dt_c = max(0, t_c - tau_c / eta*_c). Outside time and idle time have no "
        "roofline and are recoverable in full.",
        "",
    ]
    for p in report["points"]:
        lines += [
            f"### B = {p['B']}, C = {p['C']:,}",
            "",
            "| component | t_c (ms) | tau_c (ms) | eta_c | bound | dt_c (ms) |",
            "|---|--:|--:|--:|---|--:|",
        ]
        for name, comp in p["components"].items():
            lines.append(
                f"| {name} | {_ms(comp['t'])} | {_ms(comp['roof']) if comp['roof'] else '–'} | "
                f"{_ratio(comp['eta'])} | {comp.get('bound', '–')} | {_ms(comp['recoverable'])} |"
            )
        lines.append("")
    return "\n".join(lines)
