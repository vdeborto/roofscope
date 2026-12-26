"""Decoders: the passes of a cycle and the per-step cost."""

import json
from pathlib import Path

import pytest

from roofscope.core import costmodel as cm
from roofscope.core import (
    decoders,
    structure,
)
from roofscope.core.decoders import DECODERS, step_cost, tokens_per_step

MODEL = cm.gemma4_26b("diffusiongemma-26B-A4B-it")


def test_tokens_per_step():
    w = cm.Work(B=4)
    assert tokens_per_step(DECODERS["ar"], w) == 4
    assert tokens_per_step(DECODERS["td"], w) == pytest.approx(
        4 * 256 / 15
    )  # b tokens per S + 1 passes


def test_td_step_cost_is_the_canvas_average_of_the_calculator():
    hw = cm.HARDWARE["h200"]
    pred = cm.predict_step(MODEL, "td", 2, 4096, hw)
    cost = step_cost(
        MODEL,
        DECODERS["td"],
        2,
        4096,
        distinct_experts=None,
        fp8_weights=False,
        classes=cm.CLASSES,
    )
    for c in cm.CLASSES:
        assert cost.flops[c] == pytest.approx(pred["cls"][c]["F"])
        assert cost.bytes[c] == pytest.approx(pred["cls"][c]["Q"])


def test_fp8_weights_halve_the_weight_bytes():
    bf16 = step_cost(
        MODEL, DECODERS["ar"], 1, 1024, distinct_experts=8.0, fp8_weights=False
    )
    fp8 = step_cost(
        MODEL, DECODERS["ar"], 1, 1024, distinct_experts=8.0, fp8_weights=True
    )
    assert fp8.bytes["expert"] == pytest.approx(bf16.bytes["expert"] / 2)
    assert fp8.flops == bf16.flops


def test_measured_routing_sets_the_expert_bytes():
    few = step_cost(
        MODEL, DECODERS["td"], 1, 1024, distinct_experts=30.0, fp8_weights=True
    )
    all_ = step_cost(
        MODEL, DECODERS["td"], 1, 1024, distinct_experts=None, fp8_weights=True
    )
    assert (
        few.distinct_experts == 30.0
        and all_.distinct_experts == pytest.approx(128.0, abs=0.1)
    )
    assert few.bytes["expert"] == pytest.approx(
        all_.bytes["expert"] * 30.0 / all_.distinct_experts
    )


def test_fp8_kv_cache_halves_attention_bytes_only():

    from roofscope.core.hf_structure import structure_from_hf_config

    hf = (
        Path(__file__).parents[1]
        / "fixtures"
        / "hf_configs"
        / "Qwen_Qwen3-8B.json"
    )
    s = structure_from_hf_config(json.loads(hf.read_text()), "Qwen3-8B")
    bf16 = step_cost(
        s, DECODERS["ar"], 8, 16384, distinct_experts=None, fp8_weights=True
    )
    fp8 = step_cost(
        s,
        DECODERS["ar"],
        8,
        16384,
        distinct_experts=None,
        fp8_weights=True,
        kv_fp8=True,
    )
    assert (
        fp8.bytes["attnG"] < 0.51 * bf16.bytes["attnG"]
    )  # the cache read dominates at 16k
    assert fp8.bytes["dense"] == bf16.bytes["dense"] and fp8.flops == bf16.flops


def test_decoders_validation_and_default_classes():
    with pytest.raises(ValueError, match=">= 1"):
        decoders.BlockDiffusion().cycle(cm.Work(S=0), 1024, None)

    s = structure.Structure(
        name="hybrid",
        hidden_size=512,
        vocab_size=1000,
        tied=False,
        embedding=structure.Weights(512 * 1000),
        head=structure.Weights(512 * 1000),
        layers=(
            structure.StructureLayer(
                mixer=structure.Mixer(
                    kind="linear",
                    projections=structure.Weights(1024),
                    num_heads=4,
                    num_kv_heads=4,
                    head_size=64,
                    head_size_v=64,
                    state_elements=16 * 64,
                ),
                ffn=structure.FeedForward(
                    routed_per_expert=structure.Weights(2048),
                    num_experts=8,
                    top_k=2,
                    router=structure.Weights(64),
                    shared=structure.Weights(512),
                ),
                other=structure.Weights(64),
            ),
        ),
    )
    sc = decoders.step_cost(
        s,
        decoders.Autoregressive(),
        1,
        128,
        distinct_experts=None,
        fp8_weights=False,
    )
    assert "attnL" in sc.flops and "shared" in sc.flops
    assert sc.bytes["attnL"] > 0 and sc.flops["shared"] > 0
