"""From kernel labels to components, and from components to cost classes."""

import json
from pathlib import Path

import pytest

from roofscope.core import (
    components,
    structure,
)
from roofscope.core import costmodel as cm
from roofscope.core import structure as st
from roofscope.core.components import scheme_for
from roofscope.core.decoders import DECODERS, step_cost
from roofscope.core.hf_structure import (
    structure_from_hf_config,
)

HF = Path(__file__).parents[1] / "fixtures" / "hf_configs"


def load(name: str) -> st.Structure:
    return structure_from_hf_config(
        json.loads((HF / f"{name}.json").read_text()), name
    )


def test_components_scheme_drops_absent_attng_cleanly():
    s = structure.Structure(
        name="win-only",
        hidden_size=512,
        vocab_size=1000,
        tied=True,
        embedding=structure.Weights(512 * 1000),
        head=structure.Weights(512 * 1000),
        layers=(
            structure.StructureLayer(
                mixer=structure.Mixer(
                    kind="attention",
                    projections=structure.Weights(100),
                    window=127,
                    num_heads=4,
                    num_kv_heads=4,
                    head_size=64,
                    head_size_v=64,
                ),
                ffn=structure.FeedForward(dense=structure.Weights(100)),
                other=structure.Weights(10),
            ),
        ),
    )
    scheme = components.scheme_for(s)
    assert "attn_global" not in scheme.measured
    assert "attn_global" not in scheme.label_to_measured.values()
    assert scheme.cost_classes() == ("dense", "attnW", "head")
    assert "attn_global" in components.scheme_for(cm.gemma4_26b()).measured


def test_the_scheme_classes_hold_every_byte_of_the_pass():
    # predict and the report must not drop the shared-expert and linear-attention classes
    s = load("Qwen_Qwen3.5-35B-A3B")
    classes = scheme_for(s).cost_classes()
    assert {"shared", "attnL"} <= set(classes)
    cost = step_cost(
        s,
        DECODERS["ar"],
        8,
        4096,
        distinct_experts=None,
        fp8_weights=True,
        classes=classes,
    )
    every = step_cost(
        s,
        DECODERS["ar"],
        8,
        4096,
        distinct_experts=None,
        fp8_weights=True,
        classes=st.STRUCTURE_CLASSES,
    )
    assert sum(cost.bytes.values()) == pytest.approx(sum(every.bytes.values()))
