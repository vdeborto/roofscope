"""The layer-by-layer structure and its pass cost.

On the book's model the structure must give exactly the calculator's FLOPs and bytes; on the other
models of the validation set its parameter counts must match the published sizes.
"""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from roofscope.core import costmodel as cm
from roofscope.core import (
    hf_structure,
    memory,
    structure,
)
from roofscope.core import structure as st
from roofscope.core.components import scheme_for
from roofscope.core.decoders import DECODERS, step_cost
from roofscope.core.hf_structure import (
    structure_from_hf_config,
    structure_from_model,
)

HF = Path(__file__).parents[1] / "fixtures" / "hf_configs"


def load(name: str) -> st.Structure:
    return structure_from_hf_config(
        json.loads((HF / f"{name}.json").read_text()), name
    )


PASSES = [
    lambda w, C: cm.ar_decode(w, C),
    lambda w, C: cm.ar_decode(w, C, U=37.0),
    lambda w, C: cm.td_denoise(w, C, 0),
    lambda w, C: cm.td_denoise(w, C, 1, U=90.0),
    lambda w, C: cm.td_commit(w, C),
]


@pytest.mark.parametrize("self_cond", [False, True])
@pytest.mark.parametrize(
    "opts",
    [
        cm.Opts(),
        cm.Opts(bw=1.0),
        cm.Opts(kvOnce=True),
        cm.Opts(honourWindow=False),
        cm.Opts(ba=2.0),
    ],
)
def test_equals_the_book_calculator(self_cond, opts):
    model = cm.gemma4_26b(self_cond=self_cond)
    structure = structure_from_model(model)
    for B in (1, 8, 64):
        for C in (1024, 65536):
            for make in PASSES:
                spec = make(cm.Work(B=B), C)
                book, ours = (
                    cm.pass_cost(model, spec, opts),
                    st.pass_cost(structure, spec, opts),
                )
                for c in ("dense", "expert", "attnG", "attnW", "head"):
                    if (
                        c == "dense" and opts.ba
                    ):  # activations are counted by the book only (Gemma-specific)
                        continue
                    for q in ("F", "Q"):
                        assert ours.cls[c][q] == pytest.approx(
                            book.cls[c][q], rel=1e-12
                        ), (c, q, B, C)


# published sizes: model cards (total, active parameters in billions)
PUBLISHED = {
    "Qwen_Qwen3-30B-A3B": (30.5, 3.3),
    "Qwen_Qwen3-8B": (8.2, None),
    "Qwen_Qwen3-32B": (32.8, None),
    "openai_gpt-oss-20b": (20.9, None),
    "deepseek-ai_DeepSeek-V2-Lite-Chat": (15.7, None),
    "Qwen_Qwen3.5-35B-A3B": (35.0, None),
    "nvidia_NVIDIA-Nemotron-Nano-9B-v2": (8.89, None),
    "google_gemma-4-31B-it": (31.0, None),
}


@pytest.mark.parametrize("name", PUBLISHED)
def test_parameter_counts_match_the_published_sizes(name):
    total, active = PUBLISHED[name]
    counts = st.parameter_counts(load(name))
    assert counts["total"] / 1e9 == pytest.approx(total, rel=0.03)
    if active is not None:
        assert counts["active"] / 1e9 == pytest.approx(active, rel=0.03)


def test_mla_caches_one_latent_vector_per_token():
    s = load("deepseek-ai_DeepSeek-V2-Lite-Chat")
    mla = s.layers[0].mixer
    assert mla.kind == "mla" and mla.cache_elements_per_token(False) == 512 + 64
    assert (
        s.layers[0].ffn.dense is not None
        and s.layers[1].ffn.routed_per_expert is not None
    )  # first layer dense
    assert s.layers[1].ffn.shared is not None
    w = cm.Work(B=4)
    short, long = (
        st.pass_cost(s, cm.ar_decode(w, C), cm.Opts()) for C in (1024, 2048)
    )
    per_token = 27 * 4 * 576 * 2  # layers x sequences x elements x bytes
    assert long.cls["attnG"]["Q"] - short.cls["attnG"]["Q"] == pytest.approx(
        1024 * per_token
    )


def test_linear_attention_state_does_not_grow_with_context():
    s = load("Qwen_Qwen3.5-35B-A3B")
    kinds = [layer.mixer.kind for layer in s.layers]
    assert kinds.count("linear") == 30 and kinds.count("attention") == 10
    w = cm.Work(B=2)
    a, b = (
        st.pass_cost(s, cm.ar_decode(w, C), cm.Opts()) for C in (1024, 65536)
    )
    state = (
        32 * 128 * 128 + (2 * 16 * 128 + 32 * 128) * 3
    )  # recurrent state and convolution state
    assert (
        a.cls["attnL"]["Q"]
        == b.cls["attnL"]["Q"]
        == pytest.approx(30 * 2 * 2 * state * 4)
    )
    assert b.cls["attnG"]["Q"] > a.cls["attnG"]["Q"]


def test_nemotron_ffn_only_blocks_and_mamba_state():
    s = load("nvidia_NVIDIA-Nemotron-Nano-9B-v2")
    pattern = json.loads(
        (HF / "nvidia_NVIDIA-Nemotron-Nano-9B-v2.json").read_text()
    )["hybrid_override_pattern"]
    kinds = [layer.mixer.kind for layer in s.layers]
    assert (
        kinds.count("linear"),
        kinds.count("attention"),
        kinds.count("none"),
    ) == (pattern.count("M"), pattern.count("*"), pattern.count("-"))
    cost = st.pass_cost(s, cm.ar_decode(cm.Work(B=1), 4096), cm.Opts())
    assert cost.cls["dense"]["F"] > 0 and cost.cls["attnL"]["Q"] > 0


def test_quantized_checkpoints_store_fewer_bytes():
    bf16 = load("google_gemma-4-31B-it")
    w4 = load("google_gemma-4-31B-it-qat-w4a16-ct")
    spec, opts = cm.ar_decode(cm.Work(B=1), 1024), cm.Opts()
    ratio = (
        st.pass_cost(w4, spec, opts).cls["dense"]["Q"]
        / st.pass_cost(bf16, spec, opts).cls["dense"]["Q"]
    )
    assert (
        0.25 < ratio < 0.32
    )  # 4.5 bits against 16, plus norms and embedding rows at BF16
    oss = load("openai_gpt-oss-20b")
    assert oss.layers[0].ffn.routed_per_expert.bytes == pytest.approx(
        oss.layers[0].ffn.routed_per_expert.params * 4.25 / 8
    )
    assert oss.layers[0].mixer.sinks and math.isfinite(
        oss.layers[0].mixer.window
    )


def test_scheme_follows_the_components_a_model_has():
    assert set(scheme_for(load("Qwen_Qwen3-30B-A3B")).accounted) == {
        "experts",
        "dense",
        "attnG",
        "head",
    }
    assert {"shared", "attnL"} <= set(
        scheme_for(load("Qwen_Qwen3.5-35B-A3B")).accounted
    )


def test_step_cost_and_serialisation():
    s = load("Qwen_Qwen3.5-35B-A3B")
    assert st.from_dict(
        json.loads(json.dumps(st.to_dict(s), default=str))
    ) == replace(s)
    cost = step_cost(
        s,
        DECODERS["ar"],
        4,
        4096,
        distinct_experts=None,
        fp8_weights=True,
        classes=("expert", "shared", "dense", "attnG", "attnL", "head"),
    )
    assert cost.distinct_experts == pytest.approx(
        256 * (1 - (1 - 8 / 256) ** 4)
    )
    assert all(
        cost.bytes[c] > 0
        for c in ("expert", "shared", "dense", "attnG", "attnL", "head")
    )


def fake_inspection(s: st.Structure, bytes_per_param: float) -> dict:
    """What `inspect` would report for `s` if every weight were stored at `bytes_per_param`."""
    layers = []
    for layer in s.layers:
        ffn = layer.ffn
        layers.append(
            {
                "mixer": {
                    "kind": layer.mixer.kind,
                    "num_heads": layer.mixer.num_heads,
                },
                "projection_bytes": layer.mixer.projections.params
                * bytes_per_param,
                "num_experts": ffn.num_experts,
                "expert_bytes": ffn.num_experts
                * ffn.routed_per_expert.params
                * bytes_per_param
                if ffn.routed_per_expert
                else 0,
                "shared_bytes": ffn.shared.params * bytes_per_param
                if ffn.shared
                else 0,
                "router_bytes": ffn.router.params * 2 if ffn.router else 0,
                "dense_bytes": ffn.dense.params * bytes_per_param
                if ffn.dense
                else 0,
                "other_bytes": layer.other.params * 2,
            }
        )
    return {
        "layers": layers,
        "embedding_bytes": s.embedding.params * 2,
        "head_bytes": s.head.params * 2,
        "tied": False,
    }


def test_measured_bytes_replace_the_config_estimates():
    from roofscope.core.hf_structure import (
        StructureMismatch,
        with_measured_bytes,
    )

    s = load("Qwen_Qwen3.5-35B-A3B")
    measured = with_measured_bytes(s, fake_inspection(s, 1.0))
    spec = cm.ar_decode(cm.Work(B=1), 1024)
    fp8_online = st.pass_cost(s, spec, cm.Opts(bw=1.0))
    from_engine = st.pass_cost(
        measured, spec, cm.Opts()
    )  # bytes measured: Opts.bw no longer matters
    for c in ("expert", "shared"):
        assert from_engine.cls[c]["Q"] == pytest.approx(fp8_online.cls[c]["Q"])
    bad = fake_inspection(s, 1.0)
    bad["layers"][0]["mixer"]["kind"] = "attention"
    with pytest.raises(StructureMismatch, match="layer 0"):
        with_measured_bytes(s, bad)


def test_structure_mla_multi_token_sc_params_and_inf_window():
    """MLA n>1 takes min(absorbed, decompressed); sc_params included; inf window serialises as None."""
    mla_layer = structure.StructureLayer(
        mixer=structure.Mixer(
            kind="mla",
            projections=structure.Weights(1000),
            num_heads=16,
            num_kv_heads=16,
            head_size=192,
            head_size_v=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            qk_nope_head_dim=128,
        ),
        ffn=structure.FeedForward(dense=structure.Weights(1000)),
        other=structure.Weights(100),
    )
    s = structure.Structure(
        name="mla-sc",
        hidden_size=512,
        vocab_size=1000,
        tied=True,
        embedding=structure.Weights(512 * 1000),
        head=structure.Weights(512 * 1000),
        layers=(mla_layer,),
        self_conditioning_width=64,
    )
    s_no_sc = structure.Structure(
        name="mla",
        hidden_size=512,
        vocab_size=1000,
        tied=True,
        embedding=structure.Weights(512 * 1000),
        head=structure.Weights(512 * 1000),
        layers=(mla_layer,),
    )
    assert (
        structure.parameter_counts(s)["total"]
        > structure.parameter_counts(s_no_sc)["total"]
    )
    assert memory.weight_bytes(s, cm.Opts()) > memory.weight_bytes(
        s_no_sc, cm.Opts()
    )

    d = structure.to_dict(s)
    assert d["layers"][0]["mixer"]["window"] is None
    assert structure.from_dict(d).layers[0].mixer.window == math.inf

    opts = cm.Opts()
    f_one = structure.pass_cost(s, cm.ar_decode(cm.Work(B=1), 1024), opts).cls[
        "attnG"
    ]["F"]
    p_many = cm.PassSpec(
        B=1,
        n=256,
        C=1024,
        mask="block",
        logits=256,
        softEmb=False,
        scMlp=False,
        kvWrite=0,
        lam=1.0,
    )
    f_many = structure.pass_cost(s, p_many, opts).cls["attnG"]["F"]
    assert f_many < 256 * f_one


def test_hf_structure_gemma_fp8_tied_default_and_measured_bytes():
    """Gemma FP8 sets fp8_checkpoint=True, tie_word_embeddings defaults True, with_measured_bytes validates."""
    cfg = {
        "model_type": "gemma3_text",
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 4096,
        "sliding_window": 512,
        "quantization_config": {"quant_method": "fp8"},
    }
    s = hf_structure.structure_from_hf_config(cfg, name="gemma-fp8")
    assert s.fp8_checkpoint is True
    assert s.tied is True
    assert all(ly.mixer.window == 511 for ly in s.layers)

    bad_measured = {
        "layers": [
            {
                "mixer": {"kind": "attention", "num_kv_heads": 999},
                "weights": {},
            },
            {"mixer": {"kind": "attention", "num_kv_heads": 4}, "weights": {}},
        ],
        "head": {
            "tied": True,
            "embed": {"bytes": 100},
            "lm_head": {"bytes": 0},
        },
    }
    with pytest.raises(ValueError, match="num_kv_heads"):
        hf_structure.with_measured_bytes(s, bad_measured)


def test_structure_round_trip_keeps_self_conditioning_and_fp8_checkpoint():
    s = structure_from_model(cm.gemma4_26b(self_cond=True))
    assert s.self_conditioning_width > 0
    assert st.from_dict(st.to_dict(s)) == s
    fp8 = load("Qwen_Qwen3.5-35B-A3B-FP8")
    assert fp8.fp8_checkpoint and st.from_dict(st.to_dict(fp8)).fp8_checkpoint
