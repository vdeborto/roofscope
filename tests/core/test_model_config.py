"""Reading cost-model descriptions from Hugging Face configs, and refusing what is not modelled.

The configs in `fixtures/hf_configs` are the models' published `config.json` files.
"""

import json
import math
from pathlib import Path

import pytest

from roofscope.core import costmodel as cm
from roofscope.core import (
    model_config,
)
from roofscope.core.model_config import UnsupportedModel, model_from_hf_config

HF = Path(__file__).parents[1] / "fixtures" / "hf_configs"


def load(name: str) -> dict:
    return json.loads((HF / f"{name}.json").read_text())


def test_gemma4_31b_dense():
    m = model_from_hf_config(load("google_gemma-4-31B-it"))
    assert (m.d, m.fD, m.E, m.window, m.tied) == (5376, 21504, 0, 1024, True)
    kinds = [layer.attn for layer in m.layers]
    assert kinds.count("sliding") == 50 and kinds.count("global") == 10
    glob = next(layer for layer in m.layers if layer.attn == "global")
    assert (glob.h, glob.nkv, glob.kv_shared) == (512, 4, True)


def test_qwen3_moe_has_no_dense_mlp():
    """Every Qwen3-30B-A3B layer is MoE; `intermediate_size` is not a dense MLP of the model."""
    m = model_from_hf_config(load("Qwen_Qwen3-30B-A3B"))
    assert (m.fD, m.E, m.k, m.fE, m.tied, m.window) == (
        0,
        128,
        8,
        768,
        False,
        math.inf,
    )
    assert {layer.attn for layer in m.layers} == {"global"} and m.L == 48


def test_gpt_oss_expert_width_is_intermediate_size():
    m = model_from_hf_config(load("openai_gpt-oss-20b"))
    assert (m.fD, m.E, m.k, m.fE, m.window) == (0, 32, 4, 2880, 128)
    assert cm.expert_params(m) > 0


def test_dense_llama_like_model():
    m = model_from_hf_config(load("Qwen_Qwen3-8B"))
    assert m.E == 0 and m.fD == 12288


@pytest.mark.parametrize(
    "name, component",
    [
        ("deepseek-ai_DeepSeek-V2-Lite-Chat", "latent attention"),
        ("Qwen_Qwen3.5-35B-A3B", "layer types"),
        ("Qwen_Qwen3-Next-80B-A3B-Instruct", "linear attention"),
        ("nvidia_NVIDIA-Nemotron-Nano-9B-v2", "Mamba"),
    ],
)
def test_unsupported_components_are_refused_by_name(name, component):
    with pytest.raises(UnsupportedModel, match=component):
        model_from_hf_config(load(name))


def test_model_config_refuses_unsupported_and_handles_none_values():
    """model_config must refuse sparse_step>1, shared KV, per-layer input, and tolerate None keys."""
    base = {
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 4096,
        "layer_types": None,
        "sliding_window": 256,
        "enable_moe_block": False,
        "num_experts": 16,
    }
    m = model_config.model_from_hf_config(base, name="dense-none")
    assert m.E == 0
    assert m.window == 256
    assert all(ly.attn == "sliding" for ly in m.layers)

    with pytest.raises(ValueError, match="decoder_sparse_step"):
        model_config.model_from_hf_config(
            {**base, "decoder_sparse_step": 2}, name="x"
        )
    with pytest.raises(ValueError, match="num_kv_shared_layers"):
        model_config.model_from_hf_config(
            {**base, "num_kv_shared_layers": 2}, name="x"
        )
    with pytest.raises(ValueError, match="hidden_size_per_layer_input"):
        model_config.model_from_hf_config(
            {**base, "hidden_size_per_layer_input": 256}, name="x"
        )
