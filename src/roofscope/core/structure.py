"""The structure of a model, layer by layer, and the FLOPs and bytes of a pass through it.

The book's calculator (`roofscope.core.costmodel`) describes one family: every layer has the same
feed-forward block, and attention is global or sliding-window. Open-weight models vary more:
the first layers may be dense and the others MoE, experts may come with always-active shared
experts, and a layer's token mixer may be latent attention (MLA, DeepSeek), linear attention
(Gated DeltaNet, Qwen3.5) or a state-space model (Mamba-2, Nemotron-H). `Structure` describes such
a model layer by layer, and `pass_cost` computes the FLOPs and HBM bytes of a forward pass,
split into the cost classes of the report:

    dense    attention projections, dense MLP, router, norms
    expert   routed experts
    shared   shared experts (always active, every token)
    attnG    global attention (including MLA)
    attnW    sliding-window attention
    attnL    linear attention and state-space mixers (state read and written once per pass)
    head     vocabulary head

A structure comes from the engine (`roofscope.engine.vllm.inspect`, which reads the loaded model and its
stored weight bytes) or from a `config.json` (`structure_from_hf_config`). On the book's model the
pass cost equals the calculator's (`tests/core/test_structure.py`).

Notation per layer: N = B n tokens in the pass (B sequences, n new tokens each), C the context
already cached, d the hidden size.

- **Attention** with q query heads, g KV heads, head sizes h (keys) and h_v (values): a query
  attends to `keys` positions (all C + its own causal prefix, or a window of W), costing
  2 q (h + h_v) FLOPs per (query, key); the cache stores g (h + h_v) elements per token (g h when
  K = V is stored once) and is read once per sequence.
- **MLA** with latent rank d_c and rotary part d_r: the cache stores d_c + d_r elements per token.
  Decoding one token uses the absorbed form, 2 q (d_c + d_r) + 2 q d_c FLOPs per (query, key);
  passes of many tokens per sequence decompress the cached latents first (2 C d_c q (h_nope + h_v)
  FLOPs per sequence) and attend in the full head dimensions.
- **Linear mixers** keep a state of S elements per sequence whatever the context: a pass reads and
  writes it once per sequence, 2 B S b_s bytes, and costs about 6 S FLOPs per token (read-out,
  decay and rank-one update of a d_k x d_v state per head).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from roofscope.core.costmodel import Opts, PassSpec, sum_min

STRUCTURE_CLASSES = (
    "dense",
    "expert",
    "shared",
    "attnG",
    "attnW",
    "attnL",
    "head",
)
MixerKind = Literal[
    "attention", "mla", "linear", "none"
]  # none: an FFN-only block (Nemotron-H)


@dataclass(frozen=True)
class Weights:
    """A group of weights: parameter count, and the bytes they occupy when stored (scales
    included). `bytes` is None when unknown; the cost model then uses `params` times the byte width
    of `Opts` for the group's kind.
    """

    params: float
    bytes: float | None = None

    def nbytes(self, width: float) -> float:
        """Stored bytes: measured when known, else `params` x `width`."""
        return self.bytes if self.bytes is not None else self.params * width

    def scaled(self, factor: float) -> Weights:
        """Return a copy scaled by `factor`."""
        return Weights(
            self.params * factor,
            None if self.bytes is None else self.bytes * factor,
        )


@dataclass(frozen=True)
class Mixer:
    """The token mixer of one layer."""

    kind: MixerKind
    projections: Weights  # input and output projections (QKV, O; MLA down/up; linear-mixer in/out)
    window: float = (
        math.inf
    )  # attention reach in positions (window - 1), inf for global
    num_heads: int = 0
    num_kv_heads: int = 0
    head_size: int = 0
    head_size_v: int = 0
    kv_shared: bool = False  # K = V stored once (Gemma 4's global layers)
    sinks: bool = False
    # MLA
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    # linear mixers: state elements per sequence, and bytes per state element
    state_elements: float = 0.0
    state_bytes_per_element: float = 4.0

    @property
    def is_window(self) -> bool:
        """Whether this mixer is finite-window sliding attention."""
        return self.kind == "attention" and math.isfinite(self.window)

    def cache_elements_per_token(self, kv_once: bool) -> float:
        """Elements one token adds to this layer's cache. A K = V layer stores the shared tensor
        once only when the engine does (`Opts.kvOnce`; vLLM 0.28 stores K and V).
        """
        if self.kind == "mla":
            return float(self.kv_lora_rank + self.qk_rope_head_dim)
        if self.kind == "attention":
            per_head = (
                self.head_size
                if (self.kv_shared and kv_once)
                else self.head_size + self.head_size_v
            )
            return float(self.num_kv_heads * per_head)
        return 0.0


@dataclass(frozen=True)
class FeedForward:
    """The feed-forward block of one layer: any of a dense MLP, routed experts and shared experts."""

    dense: Weights | None = None
    routed_per_expert: Weights | None = None  # one expert's weights
    num_experts: int = 0
    top_k: int = 0
    router: Weights | None = None
    shared: Weights | None = None


@dataclass(frozen=True)
class StructureLayer:
    """One transformer layer: token mixer, feed-forward block, and norms."""

    mixer: Mixer
    ffn: FeedForward
    other: Weights = field(
        default_factory=lambda: Weights(0.0)
    )  # norms and the like


@dataclass(frozen=True)
class Structure:
    """A decoder-only model, layer by layer."""

    name: str
    hidden_size: int
    vocab_size: int
    layers: tuple[StructureLayer, ...]
    embedding: Weights  # the input embedding table
    head: Weights  # the vocabulary head (the embedding table again when tied)
    final_norm: Weights = field(default_factory=lambda: Weights(0.0))
    tied: bool = True
    #: TD only (DiffusionGemma): width of the self-conditioning MLP, 0 for other models
    self_conditioning_width: int = 0
    #: the checkpoint stores FP8 linear weights, so the engine runs their GEMMs on FP8 tensor cores
    fp8_checkpoint: bool = False

    @property
    def L(self) -> int:
        """Number of layers in the model."""
        return len(self.layers)

    @property
    def E(self) -> int:
        """Routed experts per MoE layer (0: a dense model)."""
        return max((layer.ffn.num_experts for layer in self.layers), default=0)

    @property
    def k(self) -> int:
        """Top-k routed experts active per token (0 for dense models)."""
        return max((layer.ffn.top_k for layer in self.layers), default=0)


# ----------------------------------------------------------------------------- one pass


@dataclass
class StructurePassCost:
    """Per-class FLOPs and HBM bytes for one forward pass."""

    cls: dict[str, dict[str, float]]
    U: float

    @property
    def F(self) -> float:
        """Total FLOPs across all cost classes."""
        return sum(c["F"] for c in self.cls.values())

    @property
    def Q(self) -> float:
        """Total HBM bytes moved across all cost classes."""
        return sum(c["Q"] for c in self.cls.values())


def _attended_keys(reach: float, C: float, n: int, mask: str) -> float:
    """Keys attended by n new queries per sequence over a cache of C positions (book's
    `attended_keys`): causal queries see the cache and their prefix, bidirectional ones the whole
    block; a window caps each query's reach.
    """
    return (
        sum_min(C, C + n - 1, reach)
        + n
        + (sum_min(0, n - 1, reach) if mask == "bidir" else 0)
    )


def _uniform_distinct(E: int, k: int, N: float) -> float:
    return E * (1 - (1 - k / E) ** N) if E > 0 else 0.0


def pass_cost(s: Structure, p: PassSpec, o: Opts) -> StructurePassCost:
    """FLOPs and bytes of one forward pass, per cost class. `p.U` is the measured number of
    distinct routed experts per MoE layer (None: independent uniform routing).

    `p.depth` scales every layer's cost (all classes but the head, which runs once per pass).
    Activations are assumed fused on chip in the layers (`Opts.ba` only enters the head), which
    is the calculator's setting `ba = 0`; at other values the two differ in the dense class.
    """
    N = p.B * p.n
    cls = {c: {"F": 0.0, "Q": 0.0} for c in STRUCTURE_CLASSES}
    used_u = 0.0
    for layer in s.layers:
        mx, ffn = layer.mixer, layer.ffn
        # dense: projections, dense MLP, router, norms; FLOPs 2 N per parameter of the linear layers
        linear_params = (
            mx.projections.params
            + (ffn.dense.params if ffn.dense else 0.0)
            + (ffn.router.params if ffn.router else 0.0)
        )
        cls["dense"]["F"] += 2 * N * linear_params
        cls["dense"]["Q"] += mx.projections.nbytes(o.bw) + (
            ffn.dense.nbytes(o.bw) if ffn.dense else 0.0
        )
        cls["dense"]["Q"] += (
            ffn.router.nbytes(o.bwOther) if ffn.router else 0.0
        ) + layer.other.nbytes(o.bwOther)
        # routed and shared experts
        if ffn.routed_per_expert is not None and ffn.num_experts > 0:
            U = (
                _uniform_distinct(ffn.num_experts, ffn.top_k, N)
                if p.U is None
                else p.U
            )
            used_u = U
            cls["expert"]["F"] += (
                2 * N * ffn.top_k * ffn.routed_per_expert.params
            )
            cls["expert"]["Q"] += U * ffn.routed_per_expert.nbytes(o.bw)
        if ffn.shared is not None:
            cls["shared"]["F"] += 2 * N * ffn.shared.params
            cls["shared"]["Q"] += ffn.shared.nbytes(o.bw)
        # token mixer
        if mx.kind == "none":
            continue
        if mx.kind == "linear":
            cls["attnL"]["F"] += 6 * N * mx.state_elements
            cls["attnL"]["Q"] += (
                2 * p.B * mx.state_elements * mx.state_bytes_per_element
            )
            continue
        reach = mx.window if (mx.is_window and o.honourWindow) else math.inf
        keys = _attended_keys(reach, p.C, p.n, p.mask)
        cached = min(p.C, reach)
        if mx.kind == "mla":
            absorbed_per_key = (
                2 * mx.num_heads * (mx.kv_lora_rank + mx.qk_rope_head_dim)
                + 2 * mx.num_heads * mx.kv_lora_rank
            )
            absorbed_flops = absorbed_per_key * p.B * keys
            if p.n == 1:  # absorbed form: attend in the latent space
                attn_flops = absorbed_flops
            else:
                # Roofline lower bound: take the cheaper of absorbed attention
                # vs decompressing cached latents into full head dimensions.
                full_per_key = (
                    2
                    * mx.num_heads
                    * (
                        mx.qk_nope_head_dim
                        + mx.qk_rope_head_dim
                        + mx.head_size_v
                    )
                )
                decompress = (
                    2
                    * p.B
                    * cached
                    * mx.kv_lora_rank
                    * mx.num_heads
                    * (mx.qk_nope_head_dim + mx.head_size_v)
                )
                decompressed_flops = full_per_key * p.B * keys + decompress
                attn_flops = min(absorbed_flops, decompressed_flops)
        else:
            attn_flops = (
                2 * mx.num_heads * (mx.head_size + mx.head_size_v) * p.B * keys
            )
        per_token = mx.cache_elements_per_token(o.kvOnce)
        kv_bytes = (
            p.B * cached * per_token * o.rkv + p.B * p.kvWrite * per_token
        ) * o.bkv
        c = "attnW" if mx.is_window and o.honourWindow else "attnG"
        cls[c]["F"] += attn_flops
        cls[c]["Q"] += kv_bytes
    if p.depth != 1.0:
        for c in ("dense", "expert", "shared", "attnG", "attnW", "attnL"):
            cls[c]["F"] *= p.depth
            cls[c]["Q"] *= p.depth
    # the input embedding rows of the pass, and the final norm when logits are computed
    cls["dense"]["Q"] += N * s.hidden_size * o.bwOther
    if p.logits > 0:
        cls["dense"]["Q"] += (
            s.final_norm.nbytes(o.bwOther)
            if s.final_norm.params
            else s.hidden_size * o.bwOther
        )
    # vocabulary head: the GEMM over the logit rows and the sampler's passes over the logits; for
    # DiffusionGemma also the self-conditioning soft embedding (the probabilities times the
    # embedding table) and the self-conditioning MLP
    d, V = s.hidden_size, s.vocab_size
    rows = p.B * p.logits
    soft = p.softEmb and s.self_conditioning_width > 0
    sc_mlp = p.scMlp and s.self_conditioning_width > 0
    cls["head"]["F"] = 2 * d * V * rows + N * (
        (2 * V * d if soft else 0)
        + (6 * d * s.self_conditioning_width if sc_mlp else 0)
    )
    head_weights = (
        (s.head.nbytes(o.bwOther) if p.logits > 0 else 0.0)
        + (s.embedding.nbytes(o.bwOther) if soft else 0.0)
        + (
            (3 * d * s.self_conditioning_width + d) * o.bwOther
            if sc_mlp
            else 0.0
        )
    )
    sc_activations = (
        N * (8 * d + 2 * s.self_conditioning_width) if sc_mlp else 0
    )
    cls["head"]["Q"] = (
        head_weights
        + (2 * rows * d + sc_activations) * o.ba
        + rows * (d * o.ba + p.lam * V * o.bl)
    )
    return StructurePassCost(cls, used_u)


def parameter_counts(s: Structure) -> dict[str, float]:
    """Total and active (top-k routed experts only) parameter counts."""
    sc_params = (
        3.0 * s.hidden_size * s.self_conditioning_width + s.hidden_size
        if s.self_conditioning_width > 0
        else 0.0
    )
    total = active = (
        s.embedding.params
        + (0.0 if s.tied else s.head.params)
        + s.final_norm.params
        + sc_params
    )
    for layer in s.layers:
        ffn = layer.ffn
        common = layer.mixer.projections.params + layer.other.params
        common += sum(
            w.params
            for w in (ffn.dense, ffn.router, ffn.shared)
            if w is not None
        )
        routed = (
            ffn.routed_per_expert.params
            if ffn.routed_per_expert is not None
            else 0.0
        )
        total += common + ffn.num_experts * routed
        active += common + ffn.top_k * routed
    return {"total": total, "active": active}


# ----------------------------------------------------------------------------- serialisation


def to_dict(s: Structure) -> dict[str, Any]:
    """Serialize a `Structure` to a JSON-compatible dictionary."""
    from dataclasses import asdict

    d = asdict(s)
    for layer in d["layers"]:
        if not math.isfinite(layer["mixer"]["window"]):
            layer["mixer"]["window"] = None
    d["schema_version"] = 1
    return d


def from_dict(d: Mapping[str, Any]) -> Structure:
    """Deserialize a `Structure` from a dictionary created by `to_dict`."""

    def w(x: Mapping[str, Any] | None) -> Weights | None:
        return (
            None
            if x is None
            else Weights(
                float(x["params"]),
                None if x.get("bytes") is None else float(x["bytes"]),
            )
        )

    def req(x: Mapping[str, Any]) -> Weights:
        out = w(x)
        assert out is not None
        return out

    layers = []
    for layer in d["layers"]:
        m = dict(layer["mixer"])
        m["projections"] = req(m["projections"])
        if m.get("window") is None:
            m["window"] = math.inf
        f = dict(layer["ffn"])
        for key in ("dense", "routed_per_expert", "router", "shared"):
            f[key] = w(f.get(key))
        layers.append(
            StructureLayer(
                Mixer(**m),
                FeedForward(**f),
                req(layer.get("other") or {"params": 0.0}),
            )
        )
    return Structure(
        d["name"],
        int(d["hidden_size"]),
        int(d["vocab_size"]),
        tuple(layers),
        req(d["embedding"]),
        req(d["head"]),
        req(d.get("final_norm") or {"params": 0.0}),
        bool(d.get("tied", True)),
        int(d.get("self_conditioning_width", 0)),
        bool(d.get("fp8_checkpoint", False)),
    )
