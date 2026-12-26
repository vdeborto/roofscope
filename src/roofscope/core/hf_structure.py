"""A `Structure` from a Hugging Face `config.json`, for the families listed below.

`roofscope.engine.vllm.inspect` reads the structure from the loaded engine, with the weight bytes as stored;
this module derives it from the config alone, for predictions without a GPU and as a cross-check
of the engine's view. Parameter counts follow the published architectures:

- **attention** (GQA): Q and O are d x (q h), K and V are d x (g h) each (one of them when K = V);
  Qwen3.5's gated attention doubles Q (query and output gate);
- **MLA** (DeepSeek-V2): Q d x q(h_nope + h_rope) (no LoRA on Q in V2-Lite), the KV down-projection
  d x (d_c + h_rope), the KV up-projection d_c x q(h_nope + h_v), O (q h_v) x d;
- **Gated DeltaNet** (Qwen3.5): in-projections d x (2 n_k d_k + 2 n_v d_v) and d x 2 n_v, the
  out-projection (n_v d_v) x d; state n_v d_k d_v per sequence plus the short-convolution state;
- **Mamba-2** (Nemotron-H): in-projection d x (2 d_in + 2 groups d_state + heads), out-projection
  d_in x d with d_in = heads x head_dim; state heads x head_dim x d_state per sequence plus the
  short-convolution state;
- **gated MLPs** (SwiGLU): 3 d f; Nemotron-H's squared-ReLU MLP: 2 d f;
- **experts**: E experts of 3 d f_E each, a router d x E, optional shared experts of total width f_S.

Weight bytes: `bytes_per_weight` gives the stored width of the linear layers (2 for BF16, 1 for FP8,
4.5 / 8 for W4A16 with group-32 BF16 scales, 4.25 / 8 for MXFP4 experts). Norms, router and
embeddings stay at 2 bytes. A config whose family is not listed here raises `UnsupportedModel`.
"""

from __future__ import annotations

import math
from typing import Any

from roofscope.core import costmodel as cm
from roofscope.core.model_config import UnsupportedModel, model_from_hf_config
from roofscope.core.structure import (
    FeedForward,
    Mixer,
    Structure,
    StructureLayer,
    Weights,
)

BF16 = 2.0
#: Recurrent state of linear mixers: vLLM 0.28 keeps it in FP32 (measured by `inspect` on Qwen3.5 and
#: Nemotron-H: about 3.9 bytes per element with the BF16 convolution state included)
STATE_BYTES = 4.0


def structure_from_model(m: cm.Model) -> Structure:
    """The book's calculator model as a structure (same parameters, layer by layer)."""
    layers = []
    for layer in m.layers:
        sliding = layer.attn == "sliding"
        mixer = Mixer(
            "attention",
            Weights(cm.attn_params(m, layer)),
            window=(m.window - 1) if sliding else math.inf,
            num_heads=layer.nq,
            num_kv_heads=layer.nkv,
            head_size=layer.h,
            head_size_v=layer.h,
            kv_shared=layer.kv_shared,
        )
        ffn = FeedForward(
            dense=Weights(cm.dense_params(m)) if m.fD else None,
            routed_per_expert=Weights(cm.expert_params(m)) if m.E else None,
            num_experts=m.E,
            top_k=m.k,
            router=Weights(cm.router_params(m)) if m.E else None,
        )
        layers.append(
            StructureLayer(mixer, ffn, Weights(cm.misc_params(m, layer)))
        )
    table = Weights(float(m.V * m.d))
    return Structure(
        m.name,
        m.d,
        m.V,
        tuple(layers),
        embedding=table,
        head=table,
        tied=m.tied,
        self_conditioning_width=m.fSC if m.self_cond else 0,
    )


def _text(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("text_config", cfg)


def _quantized_bytes(
    cfg: dict[str, Any], t: dict[str, Any]
) -> tuple[float | None, float | None]:
    """Stored bytes per weight of (dense linear layers, experts) for a quantized checkpoint, from its
    quantization config; None for an unquantized one, whose width the run decides (BF16, or FP8
    when the engine quantizes online), through `Opts`.
    """
    q = cfg.get("quantization_config") or t.get("quantization_config") or {}
    method = q.get("quant_method")
    if method == "fp8":
        return 1.0, 1.0
    if method == "mxfp4":  # experts only; attention, router and head stay BF16
        return None, 4.25 / 8
    if method == "compressed-tensors":
        group = next(iter((q.get("config_groups") or {}).values()), {}).get(
            "weights", {}
        )
        bits, size = group.get("num_bits", 16), group.get("group_size") or 0
        width = bits / 8 + (BF16 / size if size else 0.0)
        return width, width
    return None, None


def _is_fp8_checkpoint(cfg: dict[str, Any], t: dict[str, Any]) -> bool:
    """Whether the checkpoint natively stores FP8 linear weights."""
    q = cfg.get("quantization_config") or t.get("quantization_config") or {}
    method = q.get("quant_method")
    if method == "fp8":
        return True
    if method == "compressed-tensors":
        group = next(iter((q.get("config_groups") or {}).values()), {})
        weights = group.get("weights") or {}
        return weights.get("type") == "float" and weights.get("num_bits") == 8
    return False


def _attention(
    d: int,
    nq: int,
    nkv: int,
    h: int,
    *,
    window: float = math.inf,
    kv_shared: bool = False,
    gated: bool = False,
    sinks: bool = False,
    width: float | None = None,
) -> Mixer:
    params = (
        d * h * ((2 if gated else 1) * nq + nq + (1 if kv_shared else 2) * nkv)
    )
    return Mixer(
        "attention",
        _weights(params, width),
        window=window,
        num_heads=nq,
        num_kv_heads=nkv,
        head_size=h,
        head_size_v=h,
        kv_shared=kv_shared,
        sinks=sinks,
    )


def _weights(params: float, width: float | None) -> Weights:
    return Weights(params, None if width is None else params * width)


def structure_from_hf_config(
    cfg: dict[str, Any], name: str | None = None
) -> Structure:
    """The structure of a model from its config (families: Gemma 4 and DiffusionGemma, Llama,
    Qwen3 dense and MoE, gpt-oss, DeepSeek-V2/V3, Qwen3.5, Nemotron-H).
    """
    from dataclasses import replace

    t = _text(cfg)
    family = str(t.get("model_type", "")) + "|" + str(cfg.get("model_type", ""))
    name = name or str(t.get("_name_or_path") or family)
    fp8_ckpt = _is_fp8_checkpoint(cfg, t)
    if "gemma" in family:
        base = structure_from_model(model_from_hf_config(cfg, name))
        dense_w, expert_w = _quantized_bytes(cfg, t)
        if dense_w is not None or expert_w is not None:
            base = _with_widths(base, dense_w, expert_w)
        return replace(
            base,
            final_norm=Weights(float(base.hidden_size)),
            fp8_checkpoint=fp8_ckpt,
        )
    d, V = t["hidden_size"], t["vocab_size"]
    tied = bool(
        cfg.get("tie_word_embeddings", t.get("tie_word_embeddings", True))
    )
    dense_w, expert_w = _quantized_bytes(cfg, t)
    nq = t["num_attention_heads"]
    nkv = t.get("num_key_value_heads") or nq
    h = t.get("head_dim") or d // nq
    layers: list[StructureLayer] = []
    norms = Weights(2.0 * d)  # two RMSNorms per layer
    if "deepseek" in family:
        mla = _mla(t, dense_w)
        first_dense = int(t.get("first_k_dense_replace", 0))
        moe_freq = int(t.get("moe_layer_freq", 1))
        for i in range(t["num_hidden_layers"]):
            if i < first_dense or (moe_freq > 1 and i % moe_freq != 0):
                ffn = FeedForward(
                    dense=_weights(3 * d * t["intermediate_size"], dense_w)
                )
            else:
                E, f = t["n_routed_experts"], t["moe_intermediate_size"]
                shared = t.get("n_shared_experts", 0) * f
                ffn = FeedForward(
                    routed_per_expert=_weights(3 * d * f, expert_w),
                    num_experts=E,
                    top_k=t["num_experts_per_tok"],
                    router=Weights(d * E),
                    shared=_weights(3 * d * shared, dense_w)
                    if shared
                    else None,
                )
            layers.append(StructureLayer(mla, ffn, norms))
    elif "nemotron_h" in family:
        for kind in t["hybrid_override_pattern"]:
            if kind == "M":
                layers.append(
                    StructureLayer(
                        _mamba2(t, dense_w), FeedForward(), Weights(d)
                    )
                )
            elif kind == "*":
                layers.append(
                    StructureLayer(
                        _attention(d, nq, nkv, h, width=dense_w),
                        FeedForward(),
                        Weights(d),
                    )
                )
            elif kind == "-":  # squared-ReLU MLP: up and down projections
                layers.append(
                    StructureLayer(
                        Mixer("none", Weights(0.0)),
                        FeedForward(
                            dense=_weights(
                                2 * d * t["intermediate_size"], dense_w
                            )
                        ),
                        Weights(d),
                    )
                )
            else:
                raise UnsupportedModel(f"Nemotron-H block kind {kind!r}")
    elif "qwen3_5" in family or "qwen3_next" in family:
        kinds = t.get("layer_types") or [
            "full_attention"
            if (i + 1) % t["full_attention_interval"] == 0
            else "linear_attention"
            for i in range(t["num_hidden_layers"])
        ]
        E = t.get("num_experts", 0)
        shared = t.get("shared_expert_intermediate_size", 0)
        mlp_only = set(t.get("mlp_only_layers") or [])
        sparse_step = int(t.get("decoder_sparse_step", 1))
        for i, kind in enumerate(kinds):
            mixer = (
                _attention(
                    d,
                    nq,
                    nkv,
                    h,
                    gated=bool(t.get("attn_output_gate", True)),
                    width=dense_w,
                )
                if kind == "full_attention"
                else _gated_delta_net(t, dense_w)
            )
            is_moe_layer = (
                bool(E) and i not in mlp_only and (i + 1) % sparse_step == 0
            )
            if (
                is_moe_layer
            ):  # the shared expert has its own sigmoid gate, d x 1
                ffn = FeedForward(
                    routed_per_expert=_weights(
                        3 * d * t["moe_intermediate_size"], expert_w
                    ),
                    num_experts=E,
                    top_k=t["num_experts_per_tok"],
                    router=Weights(d * E),
                    shared=_weights(3 * d * shared + d, dense_w)
                    if shared
                    else None,
                )
            else:
                ffn = FeedForward(
                    dense=_weights(3 * d * t["intermediate_size"], dense_w)
                )
            layers.append(StructureLayer(mixer, ffn, norms))
    elif "gpt_oss" in family:
        window = float(t["sliding_window"]) - 1
        E, f = t["num_local_experts"], t["intermediate_size"]
        for kind in t["layer_types"]:
            mixer = _attention(
                d,
                nq,
                nkv,
                h,
                window=window if "sliding" in kind else math.inf,
                sinks=True,
                width=dense_w,
            )
            ffn = FeedForward(
                routed_per_expert=_weights(3 * d * f, expert_w),
                num_experts=E,
                top_k=t["num_experts_per_tok"],
                router=Weights(d * E),
            )
            layers.append(StructureLayer(mixer, ffn, norms))
    elif any(k in family for k in ("qwen3", "llama", "mistral")):
        moe = bool(t.get("num_experts"))
        if moe and (
            t.get("mlp_only_layers") or t.get("decoder_sparse_step", 1) != 1
        ):
            raise UnsupportedModel("Qwen3-MoE with dense layers")
        sw = t.get("sliding_window")
        use_sw = bool(t.get("use_sliding_window", sw is not None))
        layer_types = t.get("layer_types")
        max_window_layers = int(
            t.get("max_window_layers", t["num_hidden_layers"])
        )
        for i in range(t["num_hidden_layers"]):
            if layer_types is not None:
                win = (
                    float(sw) - 1
                    if (sw and "sliding" in str(layer_types[i]))
                    else math.inf
                )
            elif use_sw and sw and i < max_window_layers:
                win = float(sw) - 1
            else:
                win = math.inf
            mixer = _attention(d, nq, nkv, h, window=win, width=dense_w)
            if moe:
                E = t["num_experts"]
                ffn = FeedForward(
                    routed_per_expert=_weights(
                        3 * d * t["moe_intermediate_size"], expert_w
                    ),
                    num_experts=E,
                    top_k=t["num_experts_per_tok"],
                    router=Weights(d * E),
                )
            else:
                ffn = FeedForward(
                    dense=_weights(3 * d * t["intermediate_size"], dense_w)
                )
            layers.append(
                StructureLayer(
                    mixer,
                    ffn,
                    Weights(2.0 * d + (2.0 * h if "qwen3" in family else 0.0)),
                )
            )
    else:
        raise UnsupportedModel(f"model family {family!r}")
    table = Weights(float(V * d))
    return Structure(
        name,
        d,
        V,
        tuple(layers),
        embedding=table,
        head=table,
        final_norm=Weights(float(d)),
        tied=tied,
        fp8_checkpoint=fp8_ckpt,
    )


def _mla(t: dict[str, Any], width: float | None) -> Mixer:
    d, q = t["hidden_size"], t["num_attention_heads"]
    d_c, rope, nope, v = (
        t["kv_lora_rank"],
        t["qk_rope_head_dim"],
        t["qk_nope_head_dim"],
        t["v_head_dim"],
    )
    q_rank = t.get("q_lora_rank")
    q_params = (
        d * q * (nope + rope)
        if not q_rank
        else d * q_rank + q_rank * q * (nope + rope)
    )
    params = q_params + d * (d_c + rope) + d_c * q * (nope + v) + q * v * d
    return Mixer(
        "mla",
        _weights(params, width),
        num_heads=q,
        head_size=nope + rope,
        head_size_v=v,
        kv_lora_rank=d_c,
        qk_rope_head_dim=rope,
        qk_nope_head_dim=nope,
    )


def _gated_delta_net(t: dict[str, Any], width: float | None) -> Mixer:
    d = t["hidden_size"]
    nk, nv = t["linear_num_key_heads"], t["linear_num_value_heads"]
    dk, dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
    params = d * (2 * nk * dk + 2 * nv * dv) + d * 2 * nv + nv * dv * d
    conv = (2 * nk * dk + nv * dv) * (
        t.get("linear_conv_kernel_dim", 4) - 1
    )  # short convolution state
    return Mixer(
        "linear",
        _weights(params, width),
        num_heads=nv,
        state_elements=float(nv * dk * dv + conv),
        state_bytes_per_element=STATE_BYTES,
    )


def _mamba2(t: dict[str, Any], width: float | None) -> Mixer:
    d = t["hidden_size"]
    heads, head_dim, state = (
        t["mamba_num_heads"],
        t["mamba_head_dim"],
        t["ssm_state_size"],
    )
    groups = t.get("n_groups", t.get("mamba_num_groups", 1))
    d_in = heads * head_dim
    params = d * (2 * d_in + 2 * groups * state + heads) + d_in * d
    conv = (d_in + 2 * groups * state) * (t.get("conv_kernel", 4) - 1)
    return Mixer(
        "linear",
        _weights(params, width),
        num_heads=heads,
        state_elements=float(heads * head_dim * state + conv),
        state_bytes_per_element=STATE_BYTES,
    )


def _with_widths(
    s: Structure, dense_w: float | None, expert_w: float | None
) -> Structure:
    """The structure with stored bytes for its linear layers at the given widths."""
    from dataclasses import replace

    def w(x: Weights | None, width: float | None) -> Weights | None:
        return None if x is None else _weights(x.params, width)

    layers = tuple(
        replace(
            layer,
            mixer=replace(
                layer.mixer,
                projections=_weights(layer.mixer.projections.params, dense_w),
            ),
            ffn=replace(
                layer.ffn,
                dense=w(layer.ffn.dense, dense_w),
                routed_per_expert=w(layer.ffn.routed_per_expert, expert_w),
                shared=w(layer.ffn.shared, dense_w),
            ),
        )
        for layer in s.layers
    )
    return replace(s, layers=layers)


class StructureMismatch(ValueError):
    """The engine's view of a model disagrees with the structure derived from its config."""


def with_measured_bytes(s: Structure, inspection: dict[str, Any]) -> Structure:
    """The config-derived structure `s` with the stored bytes the engine measured
    (`roofscope.engine.vllm.inspect`). Layer kinds and shapes must agree; the engine's bytes then
    replace the config's estimates, group by group.
    """
    from dataclasses import replace

    layers = inspection["layers"]
    if len(layers) != s.L:
        raise StructureMismatch(
            f"{len(layers)} layers in the engine, {s.L} in the config"
        )
    out = []
    for i, (layer, seen) in enumerate(zip(s.layers, layers, strict=True)):
        mixer, ffn = layer.mixer, layer.ffn
        engine_kind = seen["mixer"]["kind"]
        if (
            engine_kind == "linear"
        ):  # the engine's state: recurrent and convolution states, as allocated
            mixer = replace(
                mixer,
                state_elements=float(
                    seen["mixer"].get("state_elements", mixer.state_elements)
                ),
                state_bytes_per_element=float(
                    seen["mixer"].get(
                        "state_bytes_per_element", mixer.state_bytes_per_element
                    )
                ),
            )
        if engine_kind != mixer.kind:
            raise StructureMismatch(
                f"layer {i}: mixer {engine_kind} in the engine, {mixer.kind} in the config"
            )
        if mixer.kind in ("attention", "mla"):
            seen_mx = seen["mixer"]
            for field, expected in (
                ("num_heads", mixer.num_heads),
                ("num_kv_heads", mixer.num_kv_heads),
                ("head_size", mixer.head_size),
                ("head_size_v", mixer.head_size_v),
                ("kv_lora_rank", mixer.kv_lora_rank),
            ):
                if seen_mx.get(field) not in (None, expected) and expected:
                    raise StructureMismatch(
                        f"layer {i}: {field}={seen_mx[field]} in the engine, {expected} in the config"
                    )
            if "window" in seen_mx:
                eng_win = seen_mx["window"]
                cfg_win = mixer.window if math.isfinite(mixer.window) else None
                if eng_win != cfg_win:
                    raise StructureMismatch(
                        f"layer {i}: window={eng_win} in the engine, {cfg_win} in the config"
                    )
        if seen.get("num_experts", 0) != ffn.num_experts:
            raise StructureMismatch(
                f"layer {i}: {seen.get('num_experts', 0)} experts in the engine, {ffn.num_experts} in the config"
            )
        if seen.get("top_k") not in (None, ffn.top_k):
            raise StructureMismatch(
                f"layer {i}: top_k={seen['top_k']} in the engine, {ffn.top_k} in the config"
            )

        def measured(w: Weights | None, nbytes: float) -> Weights | None:
            return None if w is None else Weights(w.params, float(nbytes))

        per_expert = seen.get("expert_bytes", 0) / max(ffn.num_experts, 1)
        out.append(
            replace(
                layer,
                mixer=replace(
                    mixer,
                    projections=Weights(
                        mixer.projections.params,
                        float(seen["projection_bytes"]),
                    ),
                ),
                ffn=replace(
                    ffn,
                    dense=measured(ffn.dense, seen["dense_bytes"]),
                    routed_per_expert=measured(
                        ffn.routed_per_expert, per_expert
                    ),
                    router=measured(ffn.router, seen["router_bytes"]),
                    shared=measured(ffn.shared, seen.get("shared_bytes", 0)),
                ),
                other=Weights(layer.other.params, float(seen["other_bytes"])),
            )
        )
    tied = bool(inspection["tied"])
    embedding = Weights(
        s.embedding.params, float(inspection["embedding_bytes"])
    )
    head = (
        embedding
        if tied
        else Weights(s.head.params, float(inspection["head_bytes"]))
    )
    return replace(
        s, layers=tuple(out), embedding=embedding, head=head, tied=tied
    )
