"""Datasheets and empirical ceilings."""

import pytest

from roofscope.core import costmodel as cm
from roofscope.core import (
    hardware,
)
from roofscope.core.hardware import (
    DATASHEETS,
    Ceilings,
    ceilings_from_measurements,
)


def test_each_rate_is_the_best_measurement_on_random_data():
    ert = {
        "bandwidth": [
            {"kind": "read", "TBps": 4.1},
            {"kind": "copy", "TBps": 4.2},
            {"kind": "write", "TBps": 4.9},
        ],
        "gemm": [
            {"dtype": "bf16", "data": "normal", "TFLOPs": 700.0},
            {"dtype": "bf16", "data": "const", "TFLOPs": 900.0},
            {"dtype": "fp8", "data": "normal", "TFLOPs": 1300.0},
        ],
        "shapes": [
            {
                "name": "qkv",
                "M": 2048,
                "N": 8192,
                "K": 2816,
                "cublas_fp8_fast": {"TFLOPs": 1450.0, "TBps": 1.0},
            }
        ],
        "attention": [{"TFLOPs": 600.0}],
    }
    c = ceilings_from_measurements(ert)
    assert c.beta == pytest.approx(4.2e12)  # writes are not a read ceiling
    assert c.pi_bf16 == pytest.approx(
        700e12
    )  # constant inputs draw less power: not counted
    assert c.pi_fp8 == pytest.approx(
        1450e12
    )  # the graph burst at the engine's shape wins
    assert c.pi_attn == pytest.approx(600e12)


def test_attention_falls_back_to_the_bf16_gemm_ceiling():
    c = ceilings_from_measurements(
        {
            "bandwidth": [{"kind": "read", "TBps": 4.0}],
            "gemm": [
                {"dtype": "bf16", "data": "normal", "TFLOPs": 700.0},
                {"dtype": "fp8", "data": "normal", "TFLOPs": 1300.0},
            ],
        }
    )
    assert c.pi_attn == c.pi_bf16


def test_ceiling_per_cost_class():
    c = Ceilings(pi_bf16=1.0, pi_fp8=2.0, pi_attn=3.0, beta=4.0)
    assert c.pi("expert", fp8=True) == 2.0 and c.pi("dense", fp8=False) == 1.0
    assert c.pi("attnG", fp8=True) == 3.0 and c.pi("attnW", fp8=True) == 3.0
    assert c.pi("head", fp8=True) == 1.0  # the vocabulary head stays in BF16


def test_datasheet_ceilings():
    c = Ceilings.from_datasheet(DATASHEETS["a100"])
    assert c.pi_fp8 == c.pi_bf16  # no FP8 tensor cores
    assert Ceilings.from_datasheet(DATASHEETS["h200"]).beta == 4.8e12


def test_a100_ceilings_and_hw_peak_fp8():
    """A100 has no FP8 tensor cores: ceilings_from_measurements must not crash or double peak."""
    ert = {
        "gemm": [
            {"dtype": "bf16", "data": "normal", "TFLOPs": 280.0},
            {"dtype": "fp16", "data": "normal", "TFLOPs": 310.0},
        ],
        "attention": [
            {"d": 128, "TFLOPs": 190.0},
        ],
        "bandwidth": [
            {"kind": "read", "TBps": 1.65},
            {"kind": "copy", "TBps": 1.40},
        ],
    }
    burst = {
        "gemm_peak_bf16": {"flops": 290e12},
        "gemm_peak_fp8": None,
        "hbm": {"read_Bps": 1.7e12, "copy_Bps": 1.8e12},
    }
    c = hardware.ceilings_from_measurements(ert, burst)
    assert c.pi_bf16 == pytest.approx(290e12)
    assert c.pi_fp8 == pytest.approx(290e12)
    assert c.beta == pytest.approx(1.8e12)
    assert c.pi_attn == pytest.approx(190e12)

    a100 = cm.HW("A100", peak=312e12, bw=2e12, peak_fp8=312e12)
    assert a100.peakFp8 == pytest.approx(312e12)
    h200 = cm.HW("H200", peak=989e12, bw=4.8e12)
    assert h200.peakFp8 == pytest.approx(2 * 989e12)


def test_shared_experts_run_on_fp8_tensor_cores_with_fp8_weights():
    c = Ceilings.from_datasheet(DATASHEETS["h200"])
    assert (
        c.pi("shared", fp8=True)
        == c.pi("expert", fp8=True)
        == DATASHEETS["h200"].fp8_flops
    )
