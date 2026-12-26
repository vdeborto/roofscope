"""Weights and caches of a point, against hand counts and against what vLLM reported.

vLLM 0.28 logs 9.09 GiB when it loads Qwen3-8B in FP8.
"""

import json
import math
from pathlib import Path

import pytest

from roofscope.core import costmodel as cm
from roofscope.core import (
    hf_structure,
    memory,
)
from roofscope.core.hf_structure import (
    structure_from_hf_config,
    structure_from_model,
)

HF = Path(__file__).parents[1] / "fixtures" / "hf_configs"
GIB = 2**30


def load(name: str):
    return structure_from_hf_config(
        json.loads((HF / f"{name}.json").read_text()), name
    )


def test_qwen3_8b_cache_per_token_is_layers_heads_and_head_size():
    s = load("Qwen_Qwen3-8B")
    # 36 layers x 8 KV heads x (128 + 128) elements x 2 bytes
    assert (
        memory.cache_bytes(s, 1, 1000, 0, cm.Opts()) == 1000 * 36 * 8 * 256 * 2
    )
    assert (
        memory.cache_bytes(s, 4, 1000, 24, cm.Opts(bkv=1.0))
        == 4 * 1024 * 36 * 8 * 256
    )


def test_qwen3_8b_fp8_weights_match_vllm():
    # vLLM 0.28: "Model loading took 9.09 GiB" (FP8 linear layers, BF16 embedding and head). That
    # figure is the memory allocated while loading, so it also counts non-weight buffers: the
    # weights alone are 8.79 GiB, 3% less
    assert memory.weight_bytes(
        load("Qwen_Qwen3-8B"), cm.Opts(bw=1.0)
    ) / GIB == pytest.approx(9.09, rel=0.05)


def test_sliding_window_layers_cache_at_most_the_window():
    s = structure_from_model(cm.gemma4_26b())
    o = cm.Opts()
    windowed = [
        layer.mixer for layer in s.layers if math.isfinite(layer.mixer.window)
    ]
    assert windowed
    per_token = {
        id(m): m.cache_elements_per_token(False) * o.bkv
        for m in (layer.mixer for layer in s.layers)
    }
    growth = memory.cache_bytes(s, 1, 20000, 0, o) - memory.cache_bytes(
        s, 1, 10000, 0, o
    )
    global_per_token = sum(
        per_token[id(layer.mixer)]
        for layer in s.layers
        if not math.isfinite(layer.mixer.window)
    )
    assert (
        growth == 10000 * global_per_token
    )  # only the global layers grow past the window


def test_linear_mixer_state_does_not_grow_with_context():
    s = load("Qwen_Qwen3.5-35B-A3B")
    linear = [layer.mixer for layer in s.layers if layer.mixer.kind == "linear"]
    attention = [
        layer.mixer for layer in s.layers if layer.mixer.kind == "attention"
    ]
    o = cm.Opts()
    state = sum(m.state_elements * m.state_bytes_per_element for m in linear)
    per_token = sum(
        m.cache_elements_per_token(False) * o.bkv for m in attention
    )
    assert memory.cache_bytes(s, 2, 100, 0, o) == pytest.approx(
        2 * (state + 100 * per_token)
    )


def test_memory_cache_bytes_honours_window_flag():
    s = hf_structure.structure_from_hf_config(
        {
            "model_type": "gemma3_text",
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 4096,
            "sliding_window": 512,
        },
        name="win",
    )
    c_win = memory.cache_bytes(s, 1, 8192, 1, cm.Opts(honourWindow=True))
    c_full = memory.cache_bytes(s, 1, 8192, 1, cm.Opts(honourWindow=False))
    assert c_full > c_win
