"""Which module of an SGLang model does what: the labels of the eager reference run.

The hooks (`roofscope.engine.vllm.hooks`) open a range ``rs:<label>@<layer>#<inv>`` around every
module that has a label, and the trace parser books each kernel to the innermost open range. This
module decides the labels from SGLang's building blocks (SGLang 0.5.23), never from attribute names that differ between model files:

- a **token mixer** is a `RadixAttention` (softmax attention, sliding window or not),
  `RadixLinearAttention` (Gated DeltaNet) or `MambaMixer2`; its **block** is its parent module
  inside the decoder layer (`self_attn`, `linear_attn`, `mixer`), and the linear layers of the
  block are its projections (`qkv_proj`, which also covers the output projection);
- the **routed experts** are a `FusedMoE` (or a subclass such as `DeepEPMoE`). SGLang selects the
  top-k experts in a `TopK` module next to the experts rather than inside them, as vLLM does; the
  `TopK` is labelled `moe` too, so that both engines book the selection kernels to the experts;
- the **router** is the linear layer named `gate` or `router` next to the experts, and the
  **shared experts** are the sibling modules whose names start with `shared_expert` (Qwen2-MoE's
  `shared_expert` and its `shared_expert_gate`, DeepSeek's `shared_experts`);
- every other linear layer of the decoder layer is the **dense MLP** (`mlp_up`), and the rest of
  the layer (norms, activation, residual additions) is `layer_other`;
- outside the layers: the token embedding (`embed`), the final norm (`final_norm`) and the
  `LogitsProcessor` (`lm_head`), which computes the vocabulary GEMM. SGLang never calls the
  `ParallelLMHead` module itself (the logits processor reads its weight), so the head is labelled
  through the logits processor.

The rules work on `(path, class names)` pairs, the class names being those of the module's type
and its bases, so that they can be tested without torch or SGLang (`module_infos` builds the pairs
from a live model).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

#: A module of the model: its dotted path and the names of its class and base classes.
ModuleInfo = tuple[str, frozenset[str]]

MIXER_CLASSES = frozenset(
    {"RadixAttention", "RadixLinearAttention", "MambaMixer2"}
)
EXPERT_CLASSES = frozenset({"FusedMoE"})
TOPK_CLASSES = frozenset({"TopK"})
#: every SGLang linear layer derives from LinearBase; torch's own Linear is used by a few models
LINEAR_CLASSES = frozenset({"LinearBase", "Linear"})
ROUTER_NAMES = ("gate", "router")
SHARED_EXPERTS_PREFIX = "shared_expert"


def module_infos(model: Any) -> list[ModuleInfo]:
    """`(path, class names)` for every module of a torch model, in `named_modules` order."""
    return [
        (name, frozenset(c.__name__ for c in type(m).__mro__))
        for name, m in model.named_modules()
    ]


def _parent(path: str) -> str:
    return path.rsplit(".", 1)[0] if "." in path else ""


def _is_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + ".")


def find_decoder_layers(modules: Sequence[ModuleInfo], num_layers: int) -> str:
    """Path of the `ModuleList` holding the `num_layers` decoder layers of the text model.

    A candidate is a `ModuleList` whose children `0 .. num_layers - 1` each contain a token mixer
    or a linear layer (Nemotron-H interleaves MLP-only layers). A vision tower's list loses
    against the text model's, and a shorter path wins among the rest.
    """
    classes = dict(modules)
    candidates = []
    for path, cls in modules:
        if "ModuleList" not in cls:
            continue
        children = [f"{path}.{i}" for i in range(num_layers)]
        if f"{path}.{num_layers}" in classes or not all(
            c in classes for c in children
        ):
            continue
        if all(_layer_has_compute(modules, c) for c in children):
            candidates.append(path)
    if not candidates:
        raise RuntimeError(f"no list of {num_layers} decoder layers found")
    candidates.sort(key=lambda p: ("vision" in p or "visual" in p, len(p)))
    return candidates[0]


def _layer_has_compute(modules: Sequence[ModuleInfo], layer: str) -> bool:
    return any(
        _is_under(p, layer) and (cls & (MIXER_CLASSES | LINEAR_CLASSES))
        for p, cls in modules
    )


@dataclass
class LayerRoles:
    """Module paths by role within one decoder layer (full paths)."""

    mixer: str | None = None
    mixer_block: str | None = None
    projections: list[str] = field(default_factory=list)
    experts: str | None = None
    topk: str | None = None
    router: str | None = None
    shared_experts: list[str] = field(default_factory=list)
    dense: list[str] = field(default_factory=list)


def layer_roles(modules: Sequence[ModuleInfo], layer: str) -> LayerRoles:
    """The roles of the modules under the decoder layer at path `layer`."""
    inside = [(p, cls) for p, cls in modules if p.startswith(layer + ".")]
    roles = LayerRoles()
    for path, cls in inside:
        if roles.mixer is None and cls & MIXER_CLASSES:
            roles.mixer = path
        if roles.experts is None and cls & EXPERT_CLASSES:
            roles.experts = path
    if roles.mixer is not None:
        parent = _parent(roles.mixer)
        # a mixer directly under the layer is its own block
        roles.mixer_block = roles.mixer if parent == layer else parent
    if roles.experts is not None:
        moe_block = _parent(roles.experts)
        siblings = {p: cls for p, cls in inside if _parent(p) == moe_block}
        layer_children = {p: cls for p, cls in inside if _parent(p) == layer}
        roles.topk = next(
            (p for p, cls in siblings.items() if cls & TOPK_CLASSES), None
        )
        roles.router = next(
            (
                f"{moe_block}.{n}"
                for n in ROUTER_NAMES
                if f"{moe_block}.{n}" in siblings
            ),
            next(
                (
                    f"{layer}.{n}"
                    for n in ROUTER_NAMES
                    if f"{layer}.{n}" in layer_children
                ),
                None,
            ),
        )
        roles.shared_experts = [
            p
            for p in siblings
            if p.rsplit(".", 1)[-1].startswith(SHARED_EXPERTS_PREFIX)
        ]
    taken = [
        p
        for p in (
            roles.mixer_block,
            roles.experts,
            roles.topk,
            roles.router,
            *roles.shared_experts,
        )
        if p
    ]
    for path, cls in inside:
        if not cls & LINEAR_CLASSES:
            continue
        if (
            roles.mixer_block
            and _is_under(path, roles.mixer_block)
            and path != roles.mixer
        ):
            if "conv1d" in path.rsplit(".", 1)[-1]:
                continue
            roles.projections.append(
                path
            )  # also a mixer that holds its own projections (Mamba-2)
        elif not any(_is_under(path, t) for t in taken):
            roles.dense.append(path)
    return roles


def _model_level_label(
    cls: frozenset[str], path: str, layers: str
) -> str | None:
    """Labels of the modules outside the decoder layers."""
    if "LogitsProcessor" in cls:
        return "lm_head"
    if "VocabParallelEmbedding" in cls and "ParallelLMHead" not in cls:
        return "embed"
    norm_names = ("norm", "norm_f", "ln_f", "final_layernorm")
    parent = _parent(layers)
    if path in norm_names or any(path == f"{parent}.{n}" for n in norm_names):
        return "final_norm"
    return None


def module_labels(
    modules: Sequence[ModuleInfo], num_layers: int
) -> dict[str, tuple[str, int]]:
    """Module path -> (label, layer index; -1 outside the layers) for every module to hook.

    Ranges nest, and the innermost range wins in the trace: a projection inside the attention block
    keeps `qkv_proj`, and a norm directly under the layer falls back to `layer_other`.
    """
    layers = find_decoder_layers(modules, num_layers)
    labels: dict[str, tuple[str, int]] = {}
    for i in range(num_layers):
        path = f"{layers}.{i}"
        roles = layer_roles(modules, path)
        labels[path] = ("layer_other", i)
        if roles.mixer:
            labels[roles.mixer] = ("attn", i)
        labels.update({p: ("qkv_proj", i) for p in roles.projections})
        labels.update({p: ("mlp_up", i) for p in roles.dense})
        for role, label in (
            (roles.router, "router"),
            (roles.experts, "moe"),
            (roles.topk, "moe"),
        ):
            if role:
                labels[role] = (label, i)
        labels.update({p: ("shared_experts", i) for p in roles.shared_experts})
    for path, cls in modules:
        if not _is_under(path, layers) and (
            label := _model_level_label(cls, path, layers)
        ):
            labels[path] = (label, -1)
    return labels


def label_counts(labels: Iterable[tuple[str, int]]) -> dict[str, int]:
    """How many modules carry each label (logged by the bench loop as a sanity check)."""
    counts: dict[str, int] = {}
    for label, _ in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts
