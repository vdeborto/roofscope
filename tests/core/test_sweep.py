"""Unit tests for the unified burst-and-sustained sweep protocol."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from roofscope.cli import _ceilings
from roofscope.core.hardware import ceilings_from_sweep, sweep_summary
from roofscope.measure.sweep import (
    DEFAULT_L2_BYTES,
    PROTOCOL_VERSION,
    NVMLSample,
    _visible_nvml_device,
    analyze_pilot_case,
    choose_n_calls,
    copies_for_l2,
    generate_cases,
    params_from_pilot,
    phase2_rerun_needed,
    recommend_params,
    settling_time,
    spread_cases,
    summarize_tail,
)


def test_generate_cases_counts_and_shapes():
    cases = generate_cases(seed=42, shuffle=True)
    assert len(cases) == 378
    assert len({c.case_id for c in cases}) == 378

    counts = Counter(c.group for c in cases)
    assert counts == {
        "dense": 210,
        "head": 12,
        "soft_emb": 7,
        "expert": 24,
        "generic": 77,
        "attn_td": 12,
        "attn_ar": 16,
        "attn_ref": 2,
        "memory": 18,
    }

    # Shuffling is deterministic for a fixed seed
    assert [c.case_id for c in cases] == [
        c.case_id for c in generate_cases(seed=42, shuffle=True)
    ]
    assert [c.case_id for c in cases] != [
        c.case_id for c in generate_cases(seed=7, shuffle=True)
    ]

    # vLLM 0.28.0 duplicates K into V in qkv_global (width 10,240)
    qkv_g = [c for c in cases if c.params.get("name") == "qkv_global"]
    assert all(c.params["N"] == 10240 for c in qkv_g)
    nodup = generate_cases(shuffle=False, vllm_qkv_global_dup=False)
    assert all(
        c.params["N"] == 9216
        for c in nodup
        if c.params.get("name") == "qkv_global"
    )

    # Spread control picks 20 representative cases across all families
    sp = spread_cases(cases)
    assert len(sp) == 20
    assert {c.kind for c in sp} == {"gemm", "attention", "memory"}


def test_copies_for_l2_matches_protocol_examples():
    # 4 x 50 MB = 200 MB
    r_fp8, short_fp8 = copies_for_l2(8192 * 8192 * 1, DEFAULT_L2_BYTES)
    assert (r_fp8, short_fp8) == (3, False)

    r_bf16, short_bf16 = copies_for_l2(8192 * 8192 * 2, DEFAULT_L2_BYTES)
    assert (r_bf16, short_bf16) == (2, False)

    # Global layer KV at B=1, C=1024 (+256 canvas = 1280 tok) x 4 KB = 5.24288 MB
    r_kv, short_kv = copies_for_l2(1280 * 4096, DEFAULT_L2_BYTES)
    assert (r_kv, short_kv) == (39, False)

    # 0.25 GiB memory buffer (> 200 MB) -> R = 1
    r_mem, short_mem = copies_for_l2(256 * 2**20, DEFAULT_L2_BYTES)
    assert (r_mem, short_mem) == (1, False)

    # HBM budget cap flags r_short_of_l2
    r_cap, short_cap = copies_for_l2(
        10_000_000, DEFAULT_L2_BYTES, max_bytes=50_000_000
    )
    assert (r_cap, short_cap) == (5, True)


def test_choose_n_calls_no_contradiction_on_slow_calls():
    # Slow call (> 5 ms): n = 1 even if R = 2, and flags R > n
    assert choose_n_calls(53e-3, r_copies=2) == (1, True)
    assert choose_n_calls(53e-3, r_copies=1) == (1, False)
    assert choose_n_calls(10e-3, r_copies=1) == (1, False)

    # Medium call (1 ms < t_eager <= 5 ms): uses t_eager directly
    assert choose_n_calls(2.5e-3, r_copies=2) == (2, False)
    assert choose_n_calls(2.5e-3, r_copies=3) == (2, True)

    # Fast call (<= 1 ms): uses t_trial and enforces n >= R
    assert choose_n_calls(50e-6, r_copies=41, t_trial_s=8e-6) == (625, False)
    assert choose_n_calls(200e-6, r_copies=100, t_trial_s=100e-6) == (
        100,
        False,
    )


def test_summarize_tail_slices_monotonic_window_and_prefers_instant():
    samples = [
        NVMLSample(
            t=10.00,
            sm_mhz=1980.0,
            power_avg_w=300.0,
            power_instant_w=600.0,
            temp_c=50.0,
        ),
        NVMLSample(
            t=10.85,
            sm_mhz=1500.0,
            power_avg_w=680.0,
            power_instant_w=695.0,
            temp_c=60.0,
        ),
        NVMLSample(
            t=10.95,
            sm_mhz=1510.0,
            power_avg_w=685.0,
            power_instant_w=700.0,
            temp_c=61.0,
        ),
        NVMLSample(
            t=11.00,
            sm_mhz=1520.0,
            power_avg_w=690.0,
            power_instant_w=705.0,
            temp_c=62.0,
        ),
    ]
    # Window [10.80, 11.00] excludes the t=10.00 ramp sample
    s = summarize_tail(samples, t_end=11.00, tail_s=0.20)
    assert s["sm_mhz"] == pytest.approx(1510.0)
    assert s["power_w"] == pytest.approx(700.0)
    assert s["power_source"] == "instant"
    assert s["temp_c"] == pytest.approx(61.0)
    assert s["n_nvml_samples"] == 3
    assert s["expected_nvml_samples"] == 40
    assert s["nvml_low_samples"] is True

    # Enough samples (>= 20 of 40 in 200 ms) clears nvml_low_samples
    dense = [
        NVMLSample(
            t=10.80 + 0.005 * i,
            sm_mhz=1500.0,
            power_avg_w=685.0,
            power_instant_w=700.0,
            temp_c=60.0,
        )
        for i in range(35)
    ]
    s_ok = summarize_tail(dense, t_end=11.00, tail_s=0.20)
    assert s_ok["n_nvml_samples"] == 35
    assert s_ok["nvml_low_samples"] is False

    # Empty tail must NOT silently substitute samples from before the tail
    s_empty = summarize_tail(samples[:1], t_end=11.00, tail_s=0.20)
    assert s_empty["n_nvml_samples"] == 0
    assert s_empty["sm_mhz"] is None
    assert s_empty["power_w"] is None
    assert s_empty["power_source"] == "none"
    assert s_empty["nvml_low_samples"] is True

    # Fallback to average power when instant is unavailable
    no_inst = [
        NVMLSample(
            t=x.t,
            sm_mhz=x.sm_mhz,
            power_avg_w=x.power_avg_w,
            power_instant_w=None,
            temp_c=x.temp_c,
        )
        for x in samples
    ]
    s2 = summarize_tail(no_inst, t_end=11.00, tail_s=0.20)
    assert s2["power_w"] == pytest.approx(685.0)
    assert s2["power_source"] == "average"


def test_pilot_analysis_and_recommendations():
    # Settling time helper
    ts = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    vals = [1980.0, 1700.0, 1550.0, 1500.0, 1505.0, 1500.0, 1498.0, 1502.0]
    assert settling_time(ts, vals, rel_tol=0.01) == pytest.approx(0.3)

    # Synthetic pilot trace with ramp-up (replay 1 slower than replay 2)
    nvml = (
        [
            {
                "t": 0.5,
                "sm_mhz": 345.0,
                "power_avg_w": 100.0,
                "power_instant_w": 100.0,
                "temp_c": 45.0,
            },
            {
                "t": 2.5,
                "sm_mhz": 345.0,
                "power_avg_w": 100.0,
                "power_instant_w": 100.0,
                "temp_c": 45.0,
            },
        ]
        + [
            {
                "t": 3.0 + 0.1 * i,
                "sm_mhz": 1980.0 if i == 0 else (1650.0 if i == 1 else 1500.0),
                "power_avg_w": 500.0 if i < 5 else 690.0,
                "power_instant_w": 600.0 if i < 2 else 695.0,
                "temp_c": 55.0,
            }
            for i in range(20)
        ]
        + [
            {
                "t": 5.2,
                "sm_mhz": 1980.0,
                "power_avg_w": 300.0,
                "power_instant_w": 220.0,
                "temp_c": 54.0,
            },
            {
                "t": 5.6,
                "sm_mhz": 1980.0,
                "power_avg_w": 180.0,
                "power_instant_w": 102.0,
                "temp_c": 53.0,
            },
            {
                "t": 6.0,
                "sm_mhz": 345.0,
                "power_avg_w": 102.0,
                "power_instant_w": 100.0,
                "temp_c": 52.0,
            },
        ]
    )
    trace = {
        "case_id": "pilot:bf16_8192",
        "t_load_start": 3.0,
        "t_load_end": 5.0,
        "t_post_end": 8.0,
        "nvml": nvml,
        "replay_times_s": [0.0053, 0.0050, 0.0050, 0.0055],
        "burst_pairs": [
            {"gap_ms": 0, "t1_s": 0.0050, "t2_s": 0.0052},
            {"gap_ms": 25, "t1_s": 0.0050, "t2_s": 0.0051},
            {"gap_ms": 100, "t1_s": 0.0050, "t2_s": 0.00502},
        ],
    }
    a = analyze_pilot_case(trace)
    assert a["has_instant_power"] is True
    assert a["clock_settle_s"] == pytest.approx(0.2)
    assert a["power_instant_settle_s"] == pytest.approx(0.2)
    assert a["sustained_recovery_s"] == pytest.approx(0.6)
    assert a["replay1_vs_replay2_rate_ratio"] < 0.99
    assert a["burst_pair_gap_ms"] == 100

    rec = recommend_params([a], tail_s=0.2)
    assert rec["lead_in"] == pytest.approx(0.4)
    assert rec["g_burst"] == pytest.approx(0.15)
    assert rec["g_sustained"] == pytest.approx(1.0)
    assert rec["use_pre_roll"] is True


def test_pilot_non_monotone_pairs_ramp_up_clock_and_probes():
    # Clock remains throttled at 1600 MHz after power drops at t=5.4, only
    # recovering to 1980 MHz at t=5.8 -> NVML recovery must wait for clock too.
    nvml = (
        [
            {
                "t": 1.0,
                "sm_mhz": 345.0,
                "power_avg_w": 100.0,
                "power_instant_w": 100.0,
                "temp_c": 45.0,
            },
        ]
        + [
            {
                "t": 3.0 + 0.1 * i,
                "sm_mhz": 1980.0 if i == 0 else 1500.0,
                "power_avg_w": 690.0,
                "power_instant_w": 695.0,
                "temp_c": 55.0,
            }
            for i in range(10)
        ]
        + [
            {
                "t": 5.4,
                "sm_mhz": 1600.0,
                "power_avg_w": 105.0,
                "power_instant_w": 102.0,
                "temp_c": 52.0,
            },
            {
                "t": 5.8,
                "sm_mhz": 1980.0,
                "power_avg_w": 102.0,
                "power_instant_w": 100.0,
                "temp_c": 51.0,
            },
        ]
    )
    # Non-monotone 3x repeated burst pairs:
    # gap 0 passes (ramp-up: burst 1 slower than burst 2!), gap 25 passes,
    # gap 50 fails (median 1.03), gaps 100 and 200 pass -> must pick 100, NOT 0 or 25.
    burst_pairs = [
        # gap 0: burst 1 slow (0.0054), burst 2 fast (0.0050) -> ramp-up detected
        {"gap_ms": 0, "repeat": 0, "t1_s": 0.0054, "t2_s": 0.0050},
        {"gap_ms": 0, "repeat": 1, "t1_s": 0.0053, "t2_s": 0.0050},
        {"gap_ms": 0, "repeat": 2, "t1_s": 0.0055, "t2_s": 0.0050},
        # gap 25: noisy pass
        {"gap_ms": 25, "repeat": 0, "t1_s": 0.0050, "t2_s": 0.00502},
        {"gap_ms": 25, "repeat": 1, "t1_s": 0.0050, "t2_s": 0.00503},
        {"gap_ms": 25, "repeat": 2, "t1_s": 0.0050, "t2_s": 0.00501},
        # gap 50: fails (2 of 3 slow)
        {"gap_ms": 50, "repeat": 0, "t1_s": 0.0050, "t2_s": 0.00515},
        {"gap_ms": 50, "repeat": 1, "t1_s": 0.0050, "t2_s": 0.00516},
        {"gap_ms": 50, "repeat": 2, "t1_s": 0.0050, "t2_s": 0.00501},
        # gap 100 & 200: pass (with one noisy outlier filtered by median)
        {"gap_ms": 100, "repeat": 0, "t1_s": 0.0050, "t2_s": 0.00520},
        {"gap_ms": 100, "repeat": 1, "t1_s": 0.0050, "t2_s": 0.00502},
        {"gap_ms": 100, "repeat": 2, "t1_s": 0.0050, "t2_s": 0.00501},
        {"gap_ms": 200, "repeat": 0, "t1_s": 0.0050, "t2_s": 0.00501},
        {"gap_ms": 200, "repeat": 1, "t1_s": 0.0050, "t2_s": 0.00500},
        {"gap_ms": 200, "repeat": 2, "t1_s": 0.0050, "t2_s": 0.00502},
    ]
    # Direct sustained probes override NVML recovery: 500 ms fails, 1000 & 1500 pass
    sustained_probes = [
        {"gap_ms": 250, "t_probe_s": 0.0053, "t_rested_s": 0.0050},
        {"gap_ms": 500, "t_probe_s": 0.00515, "t_rested_s": 0.0050},
        {"gap_ms": 1000, "t_probe_s": 0.00502, "t_rested_s": 0.0050},
        {"gap_ms": 1500, "t_probe_s": 0.00501, "t_rested_s": 0.0050},
    ]
    trace = {
        "case_id": "pilot:non_monotone",
        "t_load_start": 3.0,
        "t_load_end": 5.0,
        "t_post_end": 8.0,
        "nvml": nvml,
        "replay_times_s": [0.0050, 0.0050],
        "sustained_probes": sustained_probes,
        "burst_pairs": burst_pairs,
    }
    a = analyze_pilot_case(trace)
    # NVML recovery waits for SM clock (t=5.8 -> 0.8 s, not 0.4 s when power dropped).
    assert a["sustained_nvml_recovery_s"] == pytest.approx(0.8)
    # Direct probe gives 1.0 s and sets sustained_recovery_s.
    assert a["sustained_probe_recovery_s"] == pytest.approx(1.0)
    assert a["sustained_recovery_s"] == pytest.approx(1.0)
    # Monotone suffix picks 100 ms, not 0 or 25 ms; ramp-up detected -> pre-roll on.
    assert a["burst_pair_gap_ms"] == 100
    assert a["burst_pair_saturated"] is False
    assert a["burst_pair_ramp_detected"] is True
    rec = recommend_params([a], tail_s=0.2)
    assert rec["use_pre_roll"] is True
    assert rec["g_burst"] == pytest.approx(0.15)
    assert rec["g_sustained"] == pytest.approx(1.5)


def test_ceilings_from_sweep_summary_and_cli(tmp_path: Path):
    rows = [
        # Memory: write is excluded from beta
        {
            "case_id": "m_read",
            "group": "memory",
            "kind": "memory",
            "kernel": "read",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TBps": 4.30,
        },
        {
            "case_id": "m_read",
            "group": "memory",
            "kind": "memory",
            "kernel": "read",
            "dtype": "bf16",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TBps": 4.28,
            "sm_mhz": 1980.0,
            "power_w": 520.0,
        },
        {
            "case_id": "m_write",
            "group": "memory",
            "kind": "memory",
            "kernel": "write",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TBps": 4.90,
        },
        # BF16: const and long_window (> 10 ms) excluded from burst ceiling
        {
            "case_id": "g_bf16",
            "group": "generic",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TFLOPs": 880.0,
            "TBps": 1.0,
        },
        {
            "case_id": "g_bf16",
            "group": "generic",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TFLOPs": 760.0,
            "TBps": 0.9,
            "sm_mhz": 1500.0,
            "power_w": 690.0,
        },
        {
            "case_id": "g_bf16_const",
            "group": "generic",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "const",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TFLOPs": 950.0,
        },
        {
            "case_id": "g_bf16_long",
            "group": "generic",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.015,
            "flags": {"long_window": True},
            "TFLOPs": 940.0,
        },
        {
            "case_id": "g_bf16_long",
            "group": "generic",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.015,
            "flags": {"long_window": True},
            "TFLOPs": 780.0,
            "sm_mhz": 1500.0,
            "power_w": 695.0,
        },
        # Head GEMM with high TBps must NOT set beta
        {
            "case_id": "head_m1",
            "group": "head",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TFLOPs": 10.0,
            "TBps": 4.70,
        },
        # FP8
        {
            "case_id": "g_fp8",
            "group": "dense",
            "kind": "gemm",
            "kernel": "cublas_fp8_fast",
            "dtype": "fp8",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TFLOPs": 1500.0,
        },
        {
            "case_id": "g_fp8",
            "group": "dense",
            "kind": "gemm",
            "kernel": "cublas_fp8_fast",
            "dtype": "fp8",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TFLOPs": 1250.0,
            "sm_mhz": 1400.0,
            "power_w": 695.0,
        },
        # Attention
        {
            "case_id": "a_fa3",
            "group": "attn_ref",
            "kind": "attention",
            "kernel": "fa3_ref",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.006,
            "flags": {"long_window": False},
            "TFLOPs": 720.0,
        },
        {
            "case_id": "a_fa3",
            "group": "attn_ref",
            "kind": "attention",
            "kernel": "fa3_ref",
            "dtype": "bf16",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.006,
            "flags": {"long_window": False},
            "TFLOPs": 640.0,
            "sm_mhz": 1575.0,
            "power_w": 690.0,
        },
    ]

    c = ceilings_from_sweep(rows)
    assert c.beta == pytest.approx(4.30e12)
    assert c.pi_bf16 == pytest.approx(880e12)
    assert c.pi_fp8 == pytest.approx(1500e12)
    assert c.pi_attn == pytest.approx(720e12)

    sweep_a = {
        "protocol": PROTOCOL_VERSION,
        "identity": {"uuid": "GPU-AAA", "sm_count": 132},
        "rows": rows,
    }
    sweep_b = {
        "protocol": PROTOCOL_VERSION,
        "identity": {"uuid": "GPU-BBB", "sm_count": 132},
        "rows": [
            {**rows[3], "TFLOPs": 897.6},  # +2% on GPU-B
            {**rows[4], "TFLOPs": 775.2},  # +2% on GPU-B
        ],
    }
    summ = sweep_summary(sweep_a, sweep_b)
    assert summ["burst_ceilings"]["pi_bf16"] == pytest.approx(880e12)
    # Sustained reference is not capped at 10 ms, so g_bf16_long (780) wins
    assert summ["sustained_references"]["pi_bf16"] == pytest.approx(780e12)
    fp8_ratio = next(r for r in summ["ratios"] if r["case_id"] == "g_fp8")
    assert fp8_ratio["burst_to_sustained"] == pytest.approx(1500.0 / 1250.0)
    assert fp8_ratio["flops_per_cycle_per_sm"] == pytest.approx(
        1250e12 / (1400e6 * 132)
    )
    assert summ["spread"]["distinct_gpus"] is True
    assert summ["spread"]["median_abs_rel_diff"] == pytest.approx(0.02)

    # CLI _ceilings auto-loads sweep JSON
    p = tmp_path / "h200_sweep.json"
    p.write_text(json.dumps({"result": sweep_a}))
    loaded = _ceilings(str(p), "h200")
    assert loaded.pi_fp8 == pytest.approx(1500e12)
    assert loaded.beta == pytest.approx(4.30e12)

    # Rows flagged r_short_of_l2 or r_gt_n must be excluded from BOTH burst and sustained ceilings.
    flagged_rows = [
        *rows,
        {
            "case_id": "m_read_l2",
            "group": "memory",
            "kind": "memory",
            "kernel": "read",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False, "r_short_of_l2": True},
            "TBps": 9.90,
        },
        {
            "case_id": "g_fp8_r_gt_n",
            "group": "dense",
            "kind": "gemm",
            "kernel": "cublas_fp8_fast",
            "dtype": "fp8",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False, "r_gt_n": True},
            "TFLOPs": 2200.0,
        },
        {
            "case_id": "g_fp8_r_gt_n",
            "group": "dense",
            "kind": "gemm",
            "kernel": "cublas_fp8_fast",
            "dtype": "fp8",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.005,
            "flags": {"long_window": False, "r_gt_n": True},
            "TFLOPs": 2100.0,
        },
        {
            "case_id": "a_fa3_l2",
            "group": "attn_ref",
            "kind": "attention",
            "kernel": "fa3_ref",
            "dtype": "bf16",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.006,
            "flags": {"long_window": False, "r_short_of_l2": True},
            "TFLOPs": 999.0,
        },
    ]
    cb = ceilings_from_sweep(flagged_rows, mode="burst")
    cs = ceilings_from_sweep(flagged_rows, mode="sustained")
    assert cb.beta == pytest.approx(4.30e12)
    assert cb.pi_fp8 == pytest.approx(1500e12)
    assert cs.pi_fp8 == pytest.approx(1250e12)
    assert cs.pi_attn == pytest.approx(640e12)


def _pilot_trace(burst_pairs, sustained_probes, *, pre_roll_used):
    """A minimal pilot trace: flat NVML and replays, so only probes and pairs matter."""
    nvml = [
        {
            "t": 1.0,
            "sm_mhz": 345.0,
            "power_avg_w": 100.0,
            "power_instant_w": 100.0,
            "temp_c": 45.0,
        }
    ] + [
        {
            "t": 3.0 + 0.1 * i,
            "sm_mhz": 1500.0,
            "power_avg_w": 690.0,
            "power_instant_w": 695.0,
            "temp_c": 55.0,
        }
        for i in range(10)
    ]
    return {
        "case_id": "pilot:synthetic",
        "t_load_start": 3.0,
        "t_load_end": 5.0,
        "t_post_end": 8.0,
        "nvml": nvml,
        "replay_times_s": [0.0050, 0.0050],
        "sustained_probes": sustained_probes,
        "burst_pairs": burst_pairs,
        "pre_roll_used": pre_roll_used,
    }


def _pairs_passing_from(gap_pass_ms):
    """Three repeats per gap; gaps below `gap_pass_ms` have burst 2 3% slower."""
    out = []
    for g in (0, 25, 50, 100, 200, 500, 1000):
        for r in range(3):
            out.append(
                {
                    "gap_ms": g,
                    "repeat": r,
                    "t1_s": 0.0050,
                    "t2_s": 0.00515 if g < gap_pass_ms else 0.00500,
                }
            )
    return out


def test_repeated_probes_take_the_median_per_gap():
    # One noisy repeat at every gap from 1 s on (probe 4% slow) must not push the
    # recovery out: the median of three decides each gap.
    probes = []
    for g in (250, 500, 1000, 1500, 2000, 3000):
        for r in range(3):
            slow = g < 1000 or r == 0
            probes.append(
                {
                    "gap_ms": g,
                    "repeat": r,
                    "t_probe_s": 0.0052 if slow else 0.0050,
                    "t_rested_s": 0.0050,
                }
            )
    a = analyze_pilot_case(
        _pilot_trace(_pairs_passing_from(100), probes, pre_roll_used=True)
    )
    assert a["sustained_probe_recovery_s"] == pytest.approx(1.0)
    assert a["sustained_probe_saturated"] is False
    assert recommend_params([a], tail_s=0.2)["g_sustained"] == pytest.approx(
        1.5
    )


def test_saturated_tests_are_reported_not_silent():
    # Burst 2 never recovers within 1 s, and the probe never recovers within 3 s.
    probes = [
        {"gap_ms": g, "repeat": r, "t_probe_s": 0.0052, "t_rested_s": 0.0050}
        for g in (250, 500, 1000, 1500, 2000, 3000)
        for r in range(3)
    ]
    a = analyze_pilot_case(
        _pilot_trace(_pairs_passing_from(10_000), probes, pre_roll_used=True)
    )
    assert a["burst_pair_saturated"] is True
    assert a["sustained_probe_saturated"] is True
    rec = recommend_params([a], tail_s=0.2)
    assert rec["burst_pair_saturated"] is True
    assert rec["sustained_probe_saturated"] is True
    assert rec["ok"] is False
    assert len(rec["warnings"]) == 2
    assert any("PILOT_PAIR_GAPS_MS" in w for w in rec["warnings"])
    assert any("PILOT_SUSTAINED_PROBES_MS" in w for w in rec["warnings"])


def test_ramp_up_without_pre_roll_flags_bias_and_requests_rerun():
    # Burst 1 and the rested burst pay a ramp-up (5% slow) that burst 2 and the probes
    # shortly after the load do not: both tests then pass too early.
    pairs = [
        {
            "gap_ms": g,
            "repeat": r,
            "t1_s": 0.00525 if g < 200 else 0.0050,
            "t2_s": 0.0050,
        }
        for g in (0, 25, 50, 100, 200, 500, 1000)
        for r in range(3)
    ]
    probes = [
        {"gap_ms": g, "repeat": r, "t_probe_s": 0.0050, "t_rested_s": 0.00525}
        for g in (250, 500, 1000, 1500, 2000, 3000)
        for r in range(3)
    ]
    biased = analyze_pilot_case(
        _pilot_trace(pairs, probes, pre_roll_used=False)
    )
    assert biased["burst_pair_ramp_detected"] is True
    assert biased["sustained_probe_ramp_detected"] is True
    assert biased["biased_without_pre_roll"] is True
    rec = recommend_params([biased], tail_s=0.2)
    assert rec["use_pre_roll"] is True
    assert rec["biased_without_pre_roll"] is True
    assert rec["ok"] is False
    assert any("rerun Phase 2" in w for w in rec["warnings"])
    assert phase2_rerun_needed([biased], pre_roll_used=False) is True

    # The same ramp-up seen while the pre-roll was already in use asks for no rerun,
    # but warns that ramp-up persisted and pre_roll_gb should be increased.
    with_pre_roll = analyze_pilot_case(
        _pilot_trace(pairs, probes, pre_roll_used=True)
    )
    assert with_pre_roll["biased_without_pre_roll"] is False
    assert with_pre_roll["ramp_persisted_with_pre_roll"] is True
    assert phase2_rerun_needed([with_pre_roll], pre_roll_used=True) is False
    rec_persisted = recommend_params([with_pre_roll])
    assert rec_persisted["use_pre_roll"] is True
    assert rec_persisted["ramp_persisted_with_pre_roll"] is True
    assert rec_persisted["ok"] is False
    assert any("pre_roll_gb" in w for w in rec_persisted["warnings"])
    assert not any("rerun Phase 2" in w for w in rec_persisted["warnings"])


def test_successful_phase2_rerun_keeps_use_pre_roll_true():
    # Phase 1 saw no ramp-up (replay_times_s equal); Phase 2 was rerun with pre_roll_used=True
    # and the pre-roll eliminated the ramp-up. recommend_params must still recommend the pre-roll.
    clean_probes = [
        {"gap_ms": g, "repeat": r, "t_probe_s": 0.0050, "t_rested_s": 0.0050}
        for g in (250, 500, 1000, 1500, 2000, 3000)
        for r in range(3)
    ]
    a = analyze_pilot_case(
        _pilot_trace(_pairs_passing_from(100), clean_probes, pre_roll_used=True)
    )
    assert a["burst_pair_ramp_detected"] is False
    assert a["sustained_probe_ramp_detected"] is False
    assert a["ramp_persisted_with_pre_roll"] is False
    rec = recommend_params([a], tail_s=0.2)
    assert rec["use_pre_roll"] is True
    assert rec["pre_roll_gb"] == pytest.approx(4.0)
    assert rec["ok"] is True


def test_visible_nvml_device_parses_index_and_uuid(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _visible_nvml_device() == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert _visible_nvml_device() == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234-abcd,GPU-5678")
    assert _visible_nvml_device() == "GPU-1234-abcd"


def test_sweep_summary_preserves_sustained_nvml_low_samples_flag():
    rows = [
        {
            "case_id": "m_read",
            "group": "memory",
            "kind": "memory",
            "kernel": "read",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TBps": 4.3,
        },
        {
            "case_id": "m_read",
            "group": "memory",
            "kind": "memory",
            "kernel": "read",
            "dtype": "bf16",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.005,
            "flags": {"long_window": False, "nvml_low_samples": False},
            "TBps": 4.3,
            "sm_mhz": 1980.0,
            "power_w": 520.0,
        },
        {
            "case_id": "g_bf16",
            "group": "generic",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "normal",
            "mode": "burst",
            "window_s": 0.005,
            "flags": {"long_window": False},
            "TFLOPs": 880.0,
        },
        {
            "case_id": "g_bf16",
            "group": "generic",
            "kind": "gemm",
            "kernel": "cublas_bf16",
            "dtype": "bf16",
            "data": "normal",
            "mode": "sustained",
            "window_s": 0.005,
            "flags": {"long_window": False, "nvml_low_samples": True},
            "TFLOPs": 760.0,
            "sm_mhz": 1500.0,
            "power_w": 690.0,
        },
    ]
    summ = sweep_summary({"identity": {"sm_count": 132}, "rows": rows})
    bf16_ratio = next(r for r in summ["ratios"] if r["case_id"] == "g_bf16")
    assert bf16_ratio["flags"]["nvml_low_samples"] is True


def test_params_from_pilot_loads_recommended_and_blocks_not_ok(tmp_path: Path):
    good = tmp_path / "good_pilot.json"
    good.write_text(
        json.dumps(
            {
                "result": {
                    "identity": {"uuid": "GPU-PILOT-1"},
                    "recommended": {
                        "g_burst": 0.15,
                        "g_sustained": 2.25,
                        "lead_in": 0.6,
                        "tail_s": 0.2,
                        "pre_roll_gb": 4.0,
                        "ok": True,
                        "warnings": [],
                    },
                }
            }
        )
    )
    params, meta = params_from_pilot(
        good, overrides={"seed": 7, "g_burst": None}
    )
    assert params.g_burst == pytest.approx(0.15)
    assert params.g_sustained == pytest.approx(2.25)
    assert params.lead_in == pytest.approx(0.6)
    assert params.pre_roll_gb == pytest.approx(4.0)
    assert params.seed == 7
    assert meta["file"] == str(good)
    assert meta["ok"] is True
    assert meta["uuid"] == "GPU-PILOT-1"

    bad = tmp_path / "bad_pilot.json"
    bad.write_text(
        json.dumps(
            {
                "result": {
                    "recommended": {
                        "g_burst": 0.15,
                        "g_sustained": 4.5,
                        "lead_in": 0.6,
                        "pre_roll_gb": 0.0,
                        "ok": False,
                        "warnings": ["saturated probe"],
                    }
                }
            }
        )
    )
    with pytest.raises(ValueError, match="saturated probe"):
        params_from_pilot(bad)
    forced_params, forced_meta = params_from_pilot(bad, force=True)
    assert forced_params.g_sustained == pytest.approx(4.5)
    assert forced_meta["forced"] is True
