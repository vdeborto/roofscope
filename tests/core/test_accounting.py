"""Roofline-based time accounting of one point: the components, the overheads and the step time add up."""

from dataclasses import replace

import numpy as np
import pytest

from roofscope.core import (
    accounting,
    components,
    decoders,
    hardware,
    trace,
)
from roofscope.core import costmodel as cm
from roofscope.core.accounting import (
    AccountingInputs,
    account_point,
    aggregate,
    measure_point,
)
from roofscope.core.decoders import DECODERS, step_cost
from roofscope.core.hardware import Ceilings
from roofscope.core.routing import RoutingWindows
from roofscope.core.trace import Kernel

MODEL = cm.gemma4_26b("gemma-4-26B-A4B-it", self_cond=False)


def kernel(name, step, ts, dur, label="step", layer=-1):
    return Kernel(
        name, ts, dur, "kernel", label, layer, 0, step, (1,), (128,), False
    )


def run_record(B=4, C=1024, step_ms=1.0, steps=2):
    return {
        "mode": "ar",
        "B": B,
        "C": C,
        "repeat": 0,
        "ctx_window": [C + 10, C + 20],
        "running": B,
        "engine": {"quantization": "fp8"},
        "timed": {
            "steps": steps,
            "wall_s": steps * step_ms * 1e-3,
            "step_s": [step_ms * 1e-3] * steps,
        },
        "profiled": {"steps": steps, "wall_s": steps * 1.2e-3},
    }


def test_components_outside_and_idle_add_up_to_the_step_time():
    eager = [
        kernel("gemm", 0, 0, 100, "qkv_proj", 0),
        kernel("moe", 0, 100, 300, "moe", 0),
    ]
    graph = []
    for s in range(
        2
    ):  # two steps of 600 us of kernels each, one of them a fused norm
        t0 = 1000 * s
        graph += [
            kernel("gemm", s, t0, 100),
            kernel("moe", s, t0 + 100, 300),
            kernel("triton_poi_fused_rms_norm", s, t0 + 400, 200),
        ]
    routing = RoutingWindows(
        np.ones((4, 30, 128), dtype=np.int64), n_profiled=2
    )
    rec = measure_point(
        run_record(), graph, eager, routing, MODEL, DECODERS["ar"]
    )
    comp = rec["comp"]
    assert comp["dense"] == pytest.approx(100e-6) and comp[
        "experts"
    ] == pytest.approx(300e-6)
    assert comp["outside"] == pytest.approx(
        200e-6
    )  # compiler-fused kernels count as outside the model
    assert rec["t"] == pytest.approx(1e-3)
    assert comp["idle"] == pytest.approx(1e-3 - 600e-6)
    assert sum(comp.values()) == pytest.approx(rec["t"])
    assert rec["U_meas"] == 128.0 and rec["tokens_per_step"] == 4
    assert rec["profiler_overhead"] == pytest.approx(0.2)


def test_routing_kernels_are_subtracted_from_the_step():
    graph = [
        kernel("_rs_routing_hist", 0, 0, 50),
        kernel("gemm", 0, 50, 100),
        kernel("_rs_routing_hist", 1, 1000, 50),
        kernel("gemm", 1, 1050, 100),
    ]
    rec = measure_point(
        run_record(),
        graph,
        [kernel("gemm", 0, 0, 100, "qkv_proj")],
        None,
        MODEL,
        DECODERS["ar"],
    )
    assert rec["instr"] == pytest.approx(50e-6)
    assert rec["t"] == pytest.approx(1e-3 - 50e-6)


def test_definition_6_on_one_point():
    ceil = Ceilings(pi_bf16=700e12, pi_fp8=1400e12, pi_attn=600e12, beta=4e12)
    point = {
        "t": 10e-3,
        "U_meas": 40.0,
        "U_P": 40.0,
        "C_mid": 4096.0,
        "comp": {
            "experts": 3e-3,
            "dense": 2e-3,
            "router": 0.5e-3,
            "attn_window": 1e-3,
            "attn_global": 1e-3,
            "head": 1e-3,
            "sampler": 0.2e-3,
            "selfcond": 0.0,
            "outside": 0.5e-3,
            "idle": 0.8e-3,
        },
    }
    inputs = AccountingInputs(
        MODEL, DECODERS["ar"], ceil, fp8_weights=True, targets={"experts": 0.5}
    )
    out = account_point(8, point, inputs)
    cost = step_cost(
        MODEL,
        DECODERS["ar"],
        8,
        4096.0,
        distinct_experts=40.0,
        fp8_weights=True,
        classes=("expert", "dense", "attnW", "attnG", "head"),
    )
    tau = max(cost.flops["expert"] / 1400e12, cost.bytes["expert"] / 4e12)
    experts = out["comp"]["experts"]
    assert experts["roof"] == pytest.approx(tau)
    assert experts["eta"] == pytest.approx(tau / 3e-3)
    assert experts["recoverable"] == pytest.approx(
        max(0.0, 3e-3 - tau / 0.5)
    )  # target 0.5 for experts
    assert out["comp"]["dense"]["t"] == pytest.approx(
        2.5e-3
    )  # the router counts with the dense GEMMs
    assert out["comp"]["head"]["t"] == pytest.approx(
        1.2e-3
    )  # the sampler counts with the head
    assert (
        out["comp"]["outside"]["recoverable"] == 0.5e-3
    )  # no roofline: recoverable in full
    assert out["eta"] == pytest.approx(out["roof"] / 10e-3)


def test_aggregate_takes_medians_over_repeats_and_skips_partial_points():
    base = {
        "config": "x",
        "B": 1,
        "C": 1024,
        "U_theory": 8.0,
        "tokens_per_step": 1,
        "C_mid": 2000.0,
        "unmatched_frac": 0.0,
        "instr": 0.0,
        "profiler_overhead": 0.1,
        "routing": {},
        "comp": {},
    }
    recs = [
        dict(base, t=t, U_meas=u, U_P=u)
        for t, u in ((1.0, 10.0), (3.0, 30.0), (2.0, 20.0))
    ]
    recs.append(dict(base, t=100.0, partial=True))
    agg = aggregate(recs, "x")[(1, 1024)]
    assert (
        agg["n"] == 3
        and agg["t"] == 2.0
        and agg["t_min"] == 1.0
        and agg["t_max"] == 3.0
        and agg["U_meas"] == 20.0
    )


def test_two_windows_components_use_window_p_and_the_step_uses_window_t():
    # Each component's roofline uses the expert count of window P, where its time was measured;
    # the step's roofline uses window T's, where the step time was measured.
    ceil = Ceilings(pi_bf16=700e12, pi_fp8=1400e12, pi_attn=600e12, beta=4e12)
    comp = {
        "experts": 3e-3,
        "dense": 2e-3,
        "router": 0.0,
        "attn_window": 1e-3,
        "attn_global": 1e-3,
        "head": 1e-3,
        "sampler": 0.0,
        "selfcond": 0.0,
        "outside": 0.0,
        "idle": 0.0,
    }
    point = {
        "t": 10e-3,
        "U_meas": 50.0,
        "U_P": 30.0,
        "C_mid": 4096.0,
        "comp": comp,
    }
    out = account_point(
        8,
        point,
        AccountingInputs(MODEL, DECODERS["ar"], ceil, fp8_weights=True),
    )
    classes = ("expert", "dense", "attnW", "attnG", "head")

    def roof(U, cls):
        c = step_cost(
            MODEL,
            DECODERS["ar"],
            8,
            4096.0,
            distinct_experts=U,
            fp8_weights=True,
            classes=classes,
        )
        pi = (
            1400e12
            if cls in ("expert", "dense")
            else 600e12
            if cls.startswith("attn")
            else 700e12
        )
        return max(c.flops[cls] / pi, c.bytes[cls] / 4e12)

    assert out["comp"]["experts"]["roof"] == pytest.approx(roof(30.0, "expert"))
    assert out["roof"] == pytest.approx(sum(roof(50.0, c) for c in classes))
    assert out["roof"] > sum(
        v["roof"] for v in out["comp"].values() if v["roof"]
    )  # more experts in T


def test_td_canvas_and_passes_come_from_the_run():
    from roofscope.core.decoders import tokens_per_step

    # canvas 64 and 6 denoising passes: 4 x 64 tokens per 7 steps
    assert tokens_per_step(
        DECODERS["td"], cm.Work(B=4, b=64, S=6)
    ) == pytest.approx(4 * 64 / 7)
    run = dict(run_record(B=4), mode="td", canvas=64, denoise_steps=6)
    rec = measure_point(
        run,
        [kernel("gemm", 0, 0, 100)],
        [kernel("gemm", 0, 0, 100, "qkv_proj")],
        None,
        cm.gemma4_26b(self_cond=True),
        DECODERS["td"],
    )
    assert rec["tokens_per_step"] == pytest.approx(4 * 64 / 7)
    ceil = Ceilings(pi_bf16=700e12, pi_fp8=1400e12, pi_attn=600e12, beta=4e12)
    point = {
        "t": 10e-3,
        "U_meas": 100.0,
        "U_P": 100.0,
        "C_mid": 4096.0,
        "comp": {},
    }
    small = account_point(
        4,
        point,
        AccountingInputs(
            MODEL, DECODERS["td"], ceil, True, work=cm.Work(b=64, S=6)
        ),
    )
    default = account_point(
        4, point, AccountingInputs(MODEL, DECODERS["td"], ceil, True)
    )
    assert (
        small["roof"] < default["roof"]
    )  # 64-position passes cost less than 256-position ones


def test_overlapping_kernels_rescale_components_and_labels_alike():
    eager = [
        kernel("a", 0, 0, 100, "qkv_proj", 0),
        kernel("b", 0, 0, 100, "moe", 0),
    ]
    graph = [kernel("a", s, 1000 * s, 100) for s in (0, 1)] + [
        kernel("b", s, 1000 * s, 100) for s in (0, 1)
    ]
    rec = measure_point(
        run_record(), graph, eager, None, MODEL, DECODERS["ar"]
    )  # a and b run concurrently
    assert rec["comp"]["dense"] + rec["comp"]["experts"] == pytest.approx(
        100e-6
    )
    assert rec["labels"]["qkv_proj"] == pytest.approx(rec["comp"]["dense"])


def test_accounting_concurrent_instr_and_dense_grid():
    """Concurrent instr kernels must not make busy < busy_all - instr_net or drop dense grids."""
    k_main = trace.Kernel(
        name="k_mlp",
        ts=0.0,
        dur=100.0,
        cat="kernel",
        label="mlp_up",
        layer=0,
        inv=0,
        step=0,
        grid=(1, 1, 1),
        block=(1, 1, 1),
        instr=False,
    )
    k_ins = trace.Kernel(
        name="_rs_hist",
        ts=50.0,
        dur=70.0,
        cat="kernel",
        label="",
        layer=-1,
        inv=-1,
        step=0,
        grid=(1, 1, 1),
        block=(1, 1, 1),
        instr=True,
    )
    run = {
        "B": 1,
        "C": 1024,
        "mode": "ar",
        "ctx_window": [1024, 1034],
        "timed": {"steps": 1, "wall_s": 200e-6, "step_s": [200e-6]},
        "profiled": {"steps": 1, "wall_s": 200e-6},
        "engine": {"quantization": None},
    }
    rec = accounting.measure_point(
        run,
        [k_main, k_ins],
        [k_main],
        None,
        cm.gemma4_26b(),
        decoders.Autoregressive(),
    )
    assert rec["busy"] == pytest.approx(100e-6)
    assert rec["instr"] == pytest.approx(70e-6)
    # Concurrent instr adds only 20 us of extra GPU busy time beyond k_main.
    assert rec["t"] == pytest.approx(180e-6)
    assert rec["comp"]["dense"] == pytest.approx(100e-6)

    dense_rec = {
        "config": "dense-ar",
        "B": 1,
        "C": 1024,
        "C_mid": 1029.0,
        "eager": False,
        "partial": False,
        "mode": "ar",
        "quantization": None,
        "kv_cache_dtype": "auto",
        "t": 0.010,
        "t_P_eff": 0.010,
        "instr": 0.0,
        "profiler_overhead": 0.0,
        "unmatched_frac": 0.0,
        "tokens_per_step": 1.0,
        "comp": {
            "dense": 0.004,
            "attn_window": 0.002,
            "attn_global": 0.002,
            "head": 0.001,
            "outside": 0.0005,
            "idle": 0.0005,
        },
        "idle_neg": 0.0,
        "U_meas": 0.0,
        "U_P": 0.0,
        "U_theory": 0.0,
    }
    dense_model = replace(cm.gemma4_26b(), E=0, k=0, fE=0)
    scheme = components.scheme_for(dense_model)
    agg = accounting.aggregate([dense_rec], "dense-ar", scheme=scheme)
    ceil = hardware.Ceilings.from_datasheet(hardware.DATASHEETS["h200"])
    inp = accounting.AccountingInputs(
        model=dense_model,
        decoder=decoders.Autoregressive(),
        ceilings=ceil,
        fp8_weights=False,
        kv_fp8=False,
        scheme=scheme,
    )
    acc = accounting.account_grid(
        {f"{b},{c}": v for (b, c), v in agg.items()}, inp
    )
    assert "1,1024" in acc
    assert acc["1,1024"]["U"] == 0.0
    assert acc["1,1024"]["comp"]["dense"]["t"] == pytest.approx(0.004)
