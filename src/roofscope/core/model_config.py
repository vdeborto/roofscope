"""A cost-model description (`costmodel.Model`) from a Hugging Face `config.json`.

The config of a model names its shapes with family-specific keys: the number of routed experts
is `num_experts` (Qwen, Gemma), `num_local_experts` (Mixtral, gpt-oss) or `n_routed_experts`
(DeepSeek); the expert width is `moe_intermediate_size`, except in gpt-oss where it is
`intermediate_size`. This reader knows these families and **refuses** a config with a component
the cost model does not represent yet, naming it, rather than returning a wrong description:

- latent attention (MLA: `kv_lora_rank`), linear attention or state-space layers (`layer_types`
  with `linear_attention`, `mamba`, a hybrid pattern), shared experts, and models whose first
  layers are dense and the others MoE are refused here; `roofscope.engine.vllm.inspect` reads such models from
  the engine (`roofscope.core.structure`).

The structure read from the running engine is the reference; this reader is the quick path for
predictions without a GPU, and a cross-check of the structure files.
"""

from __future__ import annotations

import math
from typing import Any

from roofscope.core.costmodel import Layer, Model


class UnsupportedModel(ValueError):
    """The config has a component the cost model does not represent."""


def _text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("text_config", cfg)


def _refuse_unsupported(t: dict[str, Any], top: dict[str, Any]) -> None:
    kinds = {str(x) for x in (t.get("layer_types") or [])}
    if t.get("kv_lora_rank"):
        raise UnsupportedModel("multi-head latent attention (kv_lora_rank)")
    if any(k not in ("full_attention", "sliding_attention") for k in kinds):
        raise UnsupportedModel(f"layer types {sorted(kinds)}")
    if t.get("full_attention_interval") or t.get("linear_num_value_heads"):
        raise UnsupportedModel("linear attention (gated delta net) layers")
    if t.get("hybrid_override_pattern") or "mamba" in str(
        t.get("model_type", "")
    ):
        raise UnsupportedModel("state-space (Mamba) layers")
    if t.get("n_shared_experts") or t.get("shared_expert_intermediate_size"):
        raise UnsupportedModel("shared experts")
    if t.get("first_k_dense_replace") or t.get("mlp_only_layers"):
        raise UnsupportedModel("dense and MoE layers mixed")
    if t.get("num_experts") and int(t.get("decoder_sparse_step", 1)) > 1:
        raise UnsupportedModel(
            "dense and MoE layers mixed (decoder_sparse_step > 1)"
        )
    if t.get("num_kv_shared_layers"):
        raise UnsupportedModel("KV-shared layers (num_kv_shared_layers)")
    if t.get("hidden_size_per_layer_input"):
        raise UnsupportedModel(
            "per-layer input embeddings (hidden_size_per_layer_input)"
        )


def model_from_hf_config(cfg: dict[str, Any], name: str | None = None) -> Model:
    """The cost-model description of a decoder-only transformer from its `config.json`.

    A model is a TD model with self-conditioning when its model_type contains 'diffusion'; its
    self-conditioning width is `self_conditioning_size` (default: `intermediate_size`).
    """
    top = cfg
    t = _text_config(cfg)
    _refuse_unsupported(t, top)
    model_type = str(t.get("model_type", "")) + str(top.get("model_type", ""))
    diffusion = "diffusion" in model_type
    nq = t["num_attention_heads"]
    h = t.get("head_dim") or t["hidden_size"] // nq
    nkv = t.get("num_key_value_heads") or nq
    # Gemma 4's global layers have their own head dimension and KV heads, and store K = V once
    hg = t.get("global_head_dim") or h
    nkvg = t.get("num_global_key_value_heads") or nkv
    k_eq_v = bool(t.get("attention_k_eq_v", diffusion))
    sw = t.get("sliding_window")
    use_sw = bool(t.get("use_sliding_window", sw is not None))
    raw_types = t.get("layer_types")
    if raw_types:
        types = raw_types
    elif use_sw and sw:
        max_w = int(t.get("max_window_layers", t["num_hidden_layers"]))
        types = [
            "sliding_attention" if i < max_w else "full_attention"
            for i in range(t["num_hidden_layers"])
        ]
    else:
        types = ["full_attention"] * t["num_hidden_layers"]
    layers = tuple(
        Layer("sliding", nq, nkv, h, False)
        if "sliding" in lt
        else Layer("global", nq, nkvg, hg, k_eq_v)
        for lt in types
    )
    moe_enabled = t.get("enable_moe_block", True)
    raw_experts = (
        t.get("num_experts")
        or t.get("num_local_experts")
        or t.get("n_routed_experts")
        or 0
    )
    experts = raw_experts if moe_enabled else 0
    gpt_oss = "gpt_oss" in model_type
    if experts and gpt_oss:
        expert_width, dense_width = t["intermediate_size"], 0
    elif experts:
        expert_width = t.get("moe_intermediate_size", 0)
        # Gemma 4 (and DiffusionGemma) run a dense MLP in parallel with the experts in every layer
        gemma_moe = "gemma" in model_type and bool(moe_enabled)
        dense_width = t.get("intermediate_size", 0) if gemma_moe else 0
    else:
        expert_width, dense_width = 0, t["intermediate_size"]
    window = sw if any("sliding" in lt for lt in types) else None
    return Model(
        name or t.get("_name_or_path", model_type),
        d=t["hidden_size"],
        V=t["vocab_size"],
        window=window or math.inf,
        fD=dense_width,
        E=experts,
        k=(t.get("top_k_experts") or t.get("num_experts_per_tok") or 0)
        if experts
        else 0,
        fE=expert_width,
        fSC=t.get("self_conditioning_size", t.get("intermediate_size", 0))
        if diffusion
        else 0,
        self_cond=diffusion,
        tied=bool(
            top.get("tie_word_embeddings", t.get("tie_word_embeddings", True))
        ),
        layers=layers,
    )
