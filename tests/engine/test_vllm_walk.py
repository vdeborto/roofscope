"""Class-based roles of the vLLM walk on small stand-in module trees (no vLLM needed).

The classes are named like vLLM's building blocks; the walk only reads class names (through the
MRO), so stand-ins with the same names exercise the same code.
"""

import pytest

torch = pytest.importorskip("torch")

from roofscope.engine.vllm import walk  # noqa: E402  (needs torch)


def make(name: str, base: type = torch.nn.Module) -> type:
    return type(name, (base,), {})


AttentionLayerBase = make("AttentionLayerBase")
QKV, Row, Merged, Replicated = (
    make(n)
    for n in (
        "QKVParallelLinear",
        "RowParallelLinear",
        "MergedColumnParallelLinear",
        "ReplicatedLinear",
    )
)
MoERunner = make("MoERunner")


class Mixer(AttentionLayerBase):  # type: ignore[valid-type,misc]
    pass


class SelfAttn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj, self.o_proj, self.attn = QKV(), Row(), Mixer()


class SharedExpert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj, self.down_proj = Merged(), Row()


class SparseBlock(torch.nn.Module):
    """Qwen3.5's MoE block: the shared expert is reachable from the block and from the runner."""

    def __init__(self):
        super().__init__()
        self.gate = Replicated()
        self.shared_expert = SharedExpert()
        self.shared_expert_gate = Replicated()
        self.experts = MoERunner()
        self.experts._shared_experts = self.shared_expert


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.mlp = SelfAttn(), SparseBlock()


def test_roles_with_an_aliased_shared_expert():
    roles = walk.layer_roles("layers.0", Layer())
    assert roles.mixer == "layers.0.self_attn.attn"
    assert sorted(roles.projections) == [
        "layers.0.self_attn.o_proj",
        "layers.0.self_attn.qkv_proj",
    ]
    assert (
        roles.experts == "layers.0.mlp.experts"
        and roles.router == "layers.0.mlp.gate"
    )
    assert roles.shared_experts in (
        "layers.0.mlp.shared_expert",
        "layers.0.mlp.experts._shared_experts",
    )
    assert (
        roles.dense == []
    )  # the shared expert's linears and gate are not a dense MLP
