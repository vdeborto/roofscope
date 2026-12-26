"""From kernel labels to the components of a step, and from components to cost classes.

Three vocabularies meet here:

- **labels** name the module that launched a kernel (`qkv_proj`, `moe`, `attn_window`, `lm_head`,
  ...); the engine hooks assign them in eager mode, and `roofscope.core.labels` carries them over to
  the production run;
- **measured components** group labels into the parts of a step that roofscope times
  (`experts`, `router`, `dense`, `attn_window`, ...), plus `outside` (kernels of no listed module:
  norms, rotary embeddings, residual additions, compiler-fused kernels) and `idle` (step time with
  no kernel running);
- **accounted components** are what the report shows: each is a set of measured components and
  the cost-model class whose FLOPs and bytes give its roofline: the router is accounted with the
  dense GEMMs, and the sampler and the self-conditioning with the vocabulary head.

`ComponentScheme` holds the three maps, so that an architecture with other components (shared
experts, linear attention) extends the scheme instead of the analysis.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

#: label -> measured component. Labels not listed here are time outside the model.
LABEL_TO_MEASURED: dict[str, str] = {
    "moe": "experts",
    "router": "router",
    "qkv_proj": "dense",
    "o_proj": "dense",
    "mlp_up": "dense",
    "mlp_down": "dense",
    "attn_window": "attn_window",
    "attn_global": "attn_global",
    "lm_head": "head",
    "logits_other": "head",
    "sampler": "sampler",
    "sc_softemb": "selfcond",
    "sc_mlp": "selfcond",
    "shared_experts": "shared",
    "attn_linear": "attn_linear",
}

#: The measured components of a step, in report order; `outside` and `idle` close the budget.
MEASURED_COMPONENTS: tuple[str, ...] = (
    "experts",
    "router",
    "dense",
    "attn_window",
    "attn_global",
    "head",
    "sampler",
    "selfcond",
    "outside",
    "idle",
)

#: accounted component -> (measured components it sums, cost-model class of its roofline).
ACCOUNTED_COMPONENTS: dict[str, tuple[tuple[str, ...], str]] = {
    "experts": (("experts",), "expert"),
    "dense": (("dense", "router"), "dense"),
    "attnW": (("attn_window",), "attnW"),
    "attnG": (("attn_global",), "attnG"),
    "head": (("head", "sampler", "selfcond"), "head"),
}

#: Parts of the step with no roofline: they count in the step time and are recoverable in full.
OVERHEADS: tuple[str, ...] = ("outside", "idle")


@dataclass(frozen=True)
class ComponentScheme:
    """The three maps for one architecture; `BOOK` is the one of the book's model pair."""

    label_to_measured: Mapping[str, str] = field(
        default_factory=lambda: dict(LABEL_TO_MEASURED)
    )
    measured: tuple[str, ...] = MEASURED_COMPONENTS
    accounted: Mapping[str, tuple[tuple[str, ...], str]] = field(
        default_factory=lambda: dict(ACCOUNTED_COMPONENTS)
    )
    overheads: tuple[str, ...] = OVERHEADS

    def measured_of(self, label: str) -> str:
        """Measured component of a kernel label; unlisted labels are time outside the model."""
        return self.label_to_measured.get(label, "outside")

    def cost_classes(self) -> tuple[str, ...]:
        """Return the cost-model classes for all accounted components."""
        return tuple(cls for _, cls in self.accounted.values())


BOOK = ComponentScheme()


def scheme_for(model: object) -> ComponentScheme:
    """The book's scheme, adapted to the model's actual components.

    Adds `shared` and `attnL` when the model has shared experts or linear
    mixers; drops `experts`, `attnW`, and `attnG` when absent and routes their
    labels to `outside` so measured components and accounted components stay
    consistent and the time budget closes.
    """
    from roofscope.core.costmodel import Model
    from roofscope.core.structure import Structure

    if not isinstance(model, (Structure, Model)):
        return BOOK
    accounted = dict(ACCOUNTED_COMPONENTS)
    measured = list(MEASURED_COMPONENTS)
    label_map = dict(LABEL_TO_MEASURED)
    if isinstance(model, Structure):
        has_shared = any(layer.ffn.shared is not None for layer in model.layers)
        has_linear = any(layer.mixer.kind == "linear" for layer in model.layers)
        has_window = any(layer.mixer.is_window for layer in model.layers)
        has_global = any(
            layer.mixer.kind == "mla"
            or (layer.mixer.kind == "attention" and not layer.mixer.is_window)
            for layer in model.layers
        )
    else:
        has_shared = False
        has_linear = False
        has_window = any(layer.attn == "sliding" for layer in model.layers)
        has_global = any(layer.attn != "sliding" for layer in model.layers)
    if has_shared:
        accounted["shared"] = (("shared",), "shared")
        measured.insert(measured.index("dense"), "shared")
    else:
        label_map.pop("shared_experts", None)
    if has_linear:
        accounted["attnL"] = (("attn_linear",), "attnL")
        measured.insert(measured.index("attn_global") + 1, "attn_linear")
    else:
        label_map.pop("attn_linear", None)
    if not has_window:
        accounted.pop("attnW", None)
        label_map.pop("attn_window", None)
        if "attn_window" in measured:
            measured.remove("attn_window")
    if not has_global:
        accounted.pop("attnG", None)
        label_map.pop("attn_global", None)
        if "attn_global" in measured:
            measured.remove("attn_global")
    if model.E == 0:
        accounted.pop("experts", None)
        label_map.pop("moe", None)
        if "experts" in measured:
            measured.remove("experts")
    return ComponentScheme(
        label_to_measured=label_map,
        measured=tuple(measured),
        accounted=accounted,
    )
