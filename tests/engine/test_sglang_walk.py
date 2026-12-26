"""Labels of SGLang modules for the eager reference run, on fake module trees (no torch, no SGLang).

The trees list the modules of SGLang 0.5.23's Qwen3 (dense), Qwen3-MoE and a Mamba-2 hybrid as
`(path, class names)` pairs, the class names being a module's class and its bases.
"""

import pytest

from roofscope.engine.sglang.routing import moe_layout
from roofscope.engine.sglang.walk import (
    find_decoder_layers,
    label_counts,
    module_infos,
    module_labels,
)

LINEAR = {
    "QKVParallelLinear": {"ColumnParallelLinear", "LinearBase"},
    "MergedColumnParallelLinear": {"ColumnParallelLinear", "LinearBase"},
    "RowParallelLinear": {"LinearBase"},
    "ReplicatedLinear": {"LinearBase"},
}


def node(path: str, cls: str) -> tuple[str, frozenset[str]]:
    return path, frozenset({cls, "Module", *LINEAR.get(cls, set())})


def head(
    layers: list[tuple[str, frozenset[str]]],
) -> list[tuple[str, frozenset[str]]]:
    """The modules around the decoder layers of a SGLang causal LM."""
    return [
        node("", "Qwen3ForCausalLM"),
        node("model", "Qwen3Model"),
        node("model.embed_tokens", "VocabParallelEmbedding"),
        node("model.layers", "ModuleList"),
        *layers,
        node("model.norm", "RMSNorm"),
        (
            "lm_head",
            frozenset({"ParallelLMHead", "VocabParallelEmbedding", "Module"}),
        ),
        node("logits_processor", "LogitsProcessor"),
        node("pooler", "Pooler"),
    ]


def attention(i: int) -> list[tuple[str, frozenset[str]]]:
    p = f"model.layers.{i}.self_attn"
    return [
        node(p, "Qwen3Attention"),
        node(f"{p}.q_norm", "RMSNorm"),
        node(f"{p}.k_norm", "RMSNorm"),
        node(f"{p}.qkv_proj", "QKVParallelLinear"),
        node(f"{p}.o_proj", "RowParallelLinear"),
        node(f"{p}.rotary_emb", "RotaryEmbedding"),
        node(f"{p}.attn", "RadixAttention"),
    ]


def dense_layer(i: int) -> list[tuple[str, frozenset[str]]]:
    p = f"model.layers.{i}"
    return [
        node(p, "Qwen3DecoderLayer"),
        *attention(i),
        node(f"{p}.mlp", "Qwen3MLP"),
        node(f"{p}.mlp.gate_up_proj", "MergedColumnParallelLinear"),
        node(f"{p}.mlp.down_proj", "RowParallelLinear"),
        node(f"{p}.mlp.act_fn", "SiluAndMul"),
        node(f"{p}.input_layernorm", "RMSNorm"),
        node(f"{p}.post_attention_layernorm", "RMSNorm"),
    ]


def moe_layer(i: int) -> list[tuple[str, frozenset[str]]]:
    p = f"model.layers.{i}"
    return [
        node(p, "Qwen3MoeDecoderLayer"),
        *attention(i),
        node(f"{p}.mlp", "Qwen3MoeSparseMoeBlock"),
        node(f"{p}.mlp.topk", "TopK"),
        (f"{p}.mlp.experts", frozenset({"DeepEPMoE", "FusedMoE", "Module"})),
        node(f"{p}.mlp.gate", "ReplicatedLinear"),
        node(f"{p}.input_layernorm", "RMSNorm"),
        node(f"{p}.post_attention_layernorm", "RMSNorm"),
    ]


def test_dense_qwen3_labels_every_component():
    labels = module_labels(head(dense_layer(0) + dense_layer(1)), num_layers=2)
    assert labels["model.layers.1"] == ("layer_other", 1)
    assert labels["model.layers.1.self_attn.attn"] == ("attn", 1)
    # the output projection belongs to the attention block, as in the vLLM walk
    assert (
        labels["model.layers.1.self_attn.qkv_proj"]
        == labels["model.layers.1.self_attn.o_proj"]
        == ("qkv_proj", 1)
    )
    assert (
        labels["model.layers.0.mlp.gate_up_proj"]
        == labels["model.layers.0.mlp.down_proj"]
        == ("mlp_up", 0)
    )
    assert labels["model.embed_tokens"] == ("embed", -1)
    assert labels["model.norm"] == ("final_norm", -1)
    assert labels["logits_processor"] == (
        "lm_head",
        -1,
    )  # SGLang never calls the ParallelLMHead module
    assert (
        "lm_head" not in labels
        and "model.layers.0.input_layernorm" not in labels
    )
    assert label_counts(labels.values()) == {
        "layer_other": 2,
        "attn": 2,
        "qkv_proj": 4,
        "mlp_up": 4,
        "embed": 1,
        "final_norm": 1,
        "lm_head": 1,
    }


def test_moe_layer_books_topk_to_the_experts_and_the_gate_to_the_router():
    labels = module_labels(head(moe_layer(0)), num_layers=1)
    assert labels["model.layers.0.mlp.experts"] == ("moe", 0)
    assert labels["model.layers.0.mlp.topk"] == (
        "moe",
        0,
    )  # vLLM selects the top-k inside its experts module
    assert labels["model.layers.0.mlp.gate"] == ("router", 0)
    assert not any(label == "mlp_up" for label, _ in labels.values())


def test_shared_experts_are_their_own_component():
    tree = [
        *moe_layer(0),
        node("model.layers.0.mlp.shared_expert", "Qwen2MoeMLP"),
        node(
            "model.layers.0.mlp.shared_expert.gate_up_proj",
            "MergedColumnParallelLinear",
        ),
        node("model.layers.0.mlp.shared_expert_gate", "ReplicatedLinear"),
    ]
    labels = module_labels(head(tree), num_layers=1)
    assert (
        labels["model.layers.0.mlp.shared_expert"]
        == labels["model.layers.0.mlp.shared_expert_gate"]
        == ("shared_experts", 0)
    )
    # a linear layer inside the shared experts keeps no label of its own: its kernels are shared_experts
    assert "model.layers.0.mlp.shared_expert.gate_up_proj" not in labels


def test_mamba_mixer_holds_its_own_projections():
    p = "model.layers.0"
    tree = [
        node(p, "NemotronHMambaDecoderLayer"),
        node(f"{p}.mixer", "MambaMixer2"),
        node(f"{p}.mixer.in_proj", "MergedColumnParallelLinear"),
        node(f"{p}.mixer.out_proj", "RowParallelLinear"),
        node(f"{p}.norm", "RMSNorm"),
    ]
    labels = module_labels(head(tree), num_layers=1)
    assert labels[f"{p}.mixer"] == ("attn", 0)
    assert (
        labels[f"{p}.mixer.in_proj"]
        == labels[f"{p}.mixer.out_proj"]
        == ("qkv_proj", 0)
    )


def test_the_text_layers_win_over_a_vision_tower():
    vision = [node("visual.blocks", "ModuleList")]
    for i in range(2):
        vision += [
            node(f"visual.blocks.{i}", "VisionBlock"),
            node(f"visual.blocks.{i}.attn", "RadixAttention"),
        ]
    assert (
        find_decoder_layers(vision + head(dense_layer(0) + dense_layer(1)), 2)
        == "model.layers"
    )
    with pytest.raises(RuntimeError, match="no list of 3 decoder layers"):
        find_decoder_layers(head(dense_layer(0) + dense_layer(1)), 3)


# ----------------------------------------------------------------------------- live objects


class FusedMoE:
    """Stands for SGLang's FusedMoE: the routing recorder reads `layer_id` and the routed experts."""

    def __init__(
        self, layer_id: int, num_experts: int, shared: int = 0
    ) -> None:
        self.layer_id, self.num_experts, self._num_global_routed = (
            layer_id,
            num_experts,
            num_experts - shared,
        )


class FakeModel:
    def __init__(self, modules: dict[str, object]) -> None:
        self._modules = modules

    def named_modules(self):
        return iter(self._modules.items())


def test_module_infos_reads_class_hierarchies():
    infos = dict(
        module_infos(
            FakeModel({"model.layers.0.mlp.experts": FusedMoE(0, 128)})
        )
    )
    assert infos["model.layers.0.mlp.experts"] == frozenset(
        {"FusedMoE", "object"}
    )


def test_moe_layout_counts_routed_experts_and_layer_rows():
    model = FakeModel(
        {
            "": object(),
            "model.layers.1.mlp.experts": FusedMoE(1, 65, shared=1),
            "model.layers.3.mlp.experts": FusedMoE(3, 65, shared=1),
        }
    )
    layout = moe_layout(model)
    assert layout is not None
    assert (
        layout.layer_ids == (1, 3)
        and layout.num_experts == 64
        and layout.num_layers == 2
    )
    assert moe_layout(FakeModel({"": object()})) is None
