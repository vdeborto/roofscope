"""Walk a loaded vLLM model: which module does what, and how many bytes its weights occupy.

Two consumers need the same walk:

- the **hooks** (`hooks.py`) need a label for every module whose kernels form a component: the
  attention layer, the projections around it, the dense MLP, the router, the routed and the shared
  experts;
- **`inspect`** (`inspect.py`) needs, per decoder layer, the kind and shapes of its token mixer and
  the stored bytes of each group of weights.

The walk finds roles from vLLM's building blocks, not from module names (vLLM 0.28):

- a token mixer is an instance of `AttentionLayerBase`: `Attention` (global or sliding window),
  `MLAAttention` (latent attention) or `MambaBase` (Mamba-2, Gated DeltaNet). Its **block** is the
  nearest ancestor inside the decoder layer (`self_attn`, `linear_attn`, `mixer`); the linear
  layers of the block are its projections;
- routed experts are a `MoERunner` (the object `FusedMoEFactory` returns, stored as `experts`); its
  `routed_experts` hold the expert weights and the expert count, its `shared_experts` (if any) the
  shared experts;
- the router is the linear layer named `gate` or `router` next to the experts (Gemma 4's router is a
  module of its own, `router`);
- the remaining linear layers of the layer form the dense MLP, and everything else (norms) is
  `layer_other`.

Bytes are counted from the tensors as stored after loading (quantized weights and their scales
included), each tensor once: vLLM keeps some tensors under two names (a tied head, Gemma 4's
wrapper layers), and some quantization backends keep weights as plain tensor attributes rather
than parameters.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

LINEAR_CLASSES = (
    "QKVParallelLinear",
    "MergedColumnParallelLinear",
    "RowParallelLinear",
    "ReplicatedLinear",
    "ColumnParallelLinear",
    "Linear",
)
ROUTER_NAMES = ("gate", "router")


def class_names(module: torch.nn.Module) -> set[str]:
    """Return all class names in module's method resolution order."""
    return {c.__name__ for c in type(module).__mro__}


def is_mixer(module: torch.nn.Module) -> bool:
    """Return whether module is an attention or Mamba token mixer."""
    return bool(
        {"AttentionLayerBase", "MLAAttention", "MambaBase"}
        & class_names(module)
    )


def is_experts(module: torch.nn.Module) -> bool:
    """Return whether module is a routed-experts MoERunner."""
    return "MoERunner" in class_names(module)


def is_linear(module: torch.nn.Module) -> bool:
    """Return whether module is one of vLLM's linear layer classes."""
    return bool(set(LINEAR_CLASSES) & class_names(module))


def _extract_tensors(value: object, depth: int = 0) -> Iterator[torch.Tensor]:
    """Yield tensors from a plain tensor, Triton tensor wrapper, or quant config."""
    tensor = _as_tensor(value)
    if tensor is not None:
        yield tensor
        return
    if (
        depth >= 2
        or value is None
        or isinstance(value, (torch.nn.Module, int, float, str, bytes, bool))
    ):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _extract_tensors(item, depth + 1)
        return
    if hasattr(value, "__dict__"):
        for attr, sub in vars(value).items():
            if "cache" in attr or attr in (
                "kv_cache",
                "ssm_state",
                "conv_state",
            ):
                continue
            yield from _extract_tensors(sub, depth + 1)


def tensors(module: torch.nn.Module) -> Iterator[torch.Tensor]:
    """Weights owned by `module`: parameters, plain tensor attributes, and quant_method scales.

    Buffers are excluded because they hold tables such as rotary cos/sin caches
    that a decode step does not read in full. Non-module `quant_method` objects
    (for example vLLM's `GptOssMxfp4MoEMethod` storing E8M0 scale tensors inside
    `w13_precision_config` / `w2_precision_config`) are traversed up to depth 2.
    """
    for m in module.modules():
        yield from m.parameters(recurse=False)
        for name, value in vars(m).items():
            # The engine binds each layer's KV cache (or recurrent state) as a plain attribute.
            if "cache" in name or name in (
                "kv_cache",
                "ssm_state",
                "conv_state",
            ):
                continue
            if name == "quant_method":
                for t in _extract_tensors(value, depth=0):
                    if not isinstance(t, torch.nn.Parameter):
                        yield t
                continue
            tensor = _as_tensor(value)
            if tensor is not None and not isinstance(
                tensor, torch.nn.Parameter
            ):
                yield tensor


def _as_tensor(value: object) -> torch.Tensor | None:
    """A tensor, or the storage of a Triton kernels tensor wrapper (vLLM's MXFP4 experts on the
    Triton backend keep their weights in such wrappers, outside `parameters()`).
    """
    if isinstance(value, torch.Tensor):
        return value
    data = getattr(getattr(value, "storage", None), "data", None)
    return data if isinstance(data, torch.Tensor) else None


def stored_bytes(
    module: torch.nn.Module, seen: set[tuple[int, int]] | None = None
) -> int:
    """Bytes of the module's tensors, counting each tensor storage slice once."""
    seen = set() if seen is None else seen
    total = 0
    for t in tensors(module):
        if t.device.type == "meta":
            continue
        nbytes = min(t.numel() * t.element_size(), t.untyped_storage().nbytes())
        key = (t.data_ptr(), nbytes)
        if key in seen:
            continue
        seen.add(key)
        total += nbytes
    return total


def find_decoder_layers(
    model: torch.nn.Module, num_layers: int
) -> tuple[str, torch.nn.ModuleList]:
    """The `ModuleList` of decoder layers: the longest list of `num_layers` modules that each hold a
    token mixer (the text model's, not a vision tower's).
    """
    candidates = []
    for name, module in model.named_modules():
        is_layer_list = (
            isinstance(module, torch.nn.ModuleList)
            and len(module) == num_layers
        )
        if is_layer_list and all(
            any(is_mixer(m) for m in layer.modules()) or _is_mlp_block(layer)
            for layer in module
        ):
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError(f"no list of {num_layers} decoder layers found")
    candidates.sort(
        key=lambda c: ("vision" in c[0] or "visual" in c[0], len(c[0]))
    )
    return candidates[0]


def _is_mlp_block(layer: torch.nn.Module) -> bool:
    """A layer without a token mixer (Nemotron-H's MLP blocks)."""
    return any(is_linear(m) for m in layer.modules())


@dataclass
class LayerRoles:
    """Module paths by role within one decoder layer (paths relative to the model)."""

    mixer: str | None = None
    mixer_block: str | None = None
    projections: list[str] = field(default_factory=list)
    experts: str | None = None
    shared_experts: str | None = None
    router: str | None = None
    dense: list[str] = field(default_factory=list)


def layer_roles(prefix: str, layer: torch.nn.Module) -> LayerRoles:
    """The modules of one decoder layer by role. A module can be reachable under several paths
    (Qwen3.5's shared expert is both `mlp.shared_expert` and `mlp.experts._shared_experts`), so the
    walk sees every path and keeps all of a role's aliases out of the dense MLP.
    """
    roles = LayerRoles()
    every_path = list(layer.named_modules(remove_duplicate=False))
    canonical = {
        id(m): n for n, m in layer.named_modules(remove_duplicate=True)
    }
    named = dict(every_path)
    for name, m in every_path:
        if is_mixer(m) and roles.mixer is None:
            roles.mixer = canonical.get(id(m), name)
        elif is_experts(m) and roles.experts is None:
            roles.experts = canonical.get(id(m), name)
    if roles.mixer is not None:
        # The mixer's block is the layer's child that contains it (`self_attn`,
        # `linear_attn`, `mixer`): MLA keeps projections beside the wrapper.
        roles.mixer_block = roles.mixer.split(".", 1)[0]
    shared_paths: list[str] = []
    if roles.experts is not None:
        runner = named[roles.experts]
        shared = getattr(runner, "shared_experts", None) or getattr(
            runner, "_shared_experts", None
        )
        if isinstance(shared, torch.nn.Module):
            shared_paths = [n for n, m in every_path if m is shared]
            roles.shared_experts = canonical.get(id(shared), shared_paths[0])
        parent = roles.experts.rsplit(".", 1)[0] if "." in roles.experts else ""
        for router_name in ROUTER_NAMES:
            candidate = f"{parent}.{router_name}" if parent else router_name
            if candidate in named or router_name in named:
                chosen = candidate if candidate in named else router_name
                roles.router = canonical.get(id(named[chosen]), chosen)
                break
    taken = [
        p for p in (roles.mixer_block, roles.experts, roles.router) if p
    ] + shared_paths
    seen: set[int] = set()
    for name, m in every_path:
        if not is_linear(m) or not name or id(m) in seen:
            continue
        seen.add(id(m))
        canon = canonical.get(id(m), name)
        leaf = canon.rsplit(".", 1)[-1]
        if (
            roles.mixer_block
            and name.startswith(roles.mixer_block + ".")
            and name != roles.mixer
        ):
            # vLLM's short depthwise conv1d inherits from ColumnParallelLinear;
            # it belongs to the linear mixer state/conv, not dense projections.
            if "conv1d" in leaf:
                continue
            roles.projections.append(canon)
        elif "shared_expert" in name and roles.shared_experts is not None:
            # Shared expert's own gate (e.g. Qwen3.5 d x 1) is outside dense MLP.
            continue
        elif not any(
            name == t or name.startswith(t + ".") for t in taken
        ) and not _inside_shared(m, shared_paths, named):
            roles.dense.append(canon)
    full = lambda p: f"{prefix}.{p}" if p else prefix
    return LayerRoles(
        full(roles.mixer) if roles.mixer else None,
        full(roles.mixer_block) if roles.mixer_block else None,
        [full(p) for p in roles.projections],
        full(roles.experts) if roles.experts else None,
        full(roles.shared_experts) if roles.shared_experts else None,
        full(roles.router) if roles.router else None,
        [full(p) for p in roles.dense],
    )


def _inside_shared(
    module: torch.nn.Module,
    shared_paths: list[str],
    named: dict[str, torch.nn.Module],
) -> bool:
    """Whether `module` is a submodule of the shared expert (under any of its paths)."""
    return any(
        module is m for path in shared_paths for m in named[path].modules()
    )


def module_labels(
    model: torch.nn.Module, num_layers: int
) -> dict[str, tuple[str, int]]:
    """Module path -> (label, layer index) for every module the hooks wrap: the decoder layer itself
    (`layer_other`), its mixer (`attn`), projections (`qkv_proj`), dense MLP (`mlp_up`), router,
    routed experts (`moe`) and shared experts (`shared_experts`). Innermost labels win in the
    trace, so a projection inside the mixer block keeps its own label.
    """
    prefix, layers = find_decoder_layers(model, num_layers)
    labels: dict[str, tuple[str, int]] = {}
    for i, layer in enumerate(layers):
        path = f"{prefix}.{i}"
        roles = layer_roles(path, layer)
        labels[path] = ("layer_other", i)
        if roles.mixer:
            labels[roles.mixer] = ("attn", i)
        # The book's models have one label per linear (qkv_proj, o_proj, mlp_up, mlp_down); here
        # every linear of the mixer block is "qkv_proj" and every linear of the dense MLP
        # "mlp_up". All four map to the same measured component (dense), so only the label names
        # are coarser.
        for p in roles.projections:
            labels[p] = ("qkv_proj", i)
        for p in roles.dense:
            labels[p] = ("mlp_up", i)
        if roles.router:
            labels[roles.router] = ("router", i)
        if roles.experts:
            labels[roles.experts] = ("moe", i)
        if roles.shared_experts:
            labels[roles.shared_experts] = ("shared_experts", i)
    return labels


def describe_mixer(m: torch.nn.Module) -> dict[str, Any]:
    """Kind and shapes of a token mixer (vLLM 0.28 attribute names)."""
    names = class_names(m)
    if "MambaBase" in names:
        shapes = m.get_state_shape()
        dtypes = m.get_state_dtype()
        elements = [float(torch.Size(s).numel()) for s in shapes]
        nbytes = [
            e * torch.empty((), dtype=dt).element_size()
            for e, dt in zip(elements, dtypes, strict=True)
        ]
        return {
            "kind": "linear",
            "num_heads": int(
                getattr(m, "num_heads", getattr(m, "num_v_heads", 0)) or 0
            ),
            "state_elements": sum(elements),
            "state_bytes_per_element": sum(nbytes) / max(sum(elements), 1.0),
        }
    if "MLAAttention" in names:
        window = getattr(m, "sliding_window", None)
        return {
            "kind": "mla",
            "num_heads": int(m.num_heads),
            "kv_lora_rank": int(m.kv_lora_rank),
            "qk_rope_head_dim": int(m.qk_rope_head_dim),
            "qk_nope_head_dim": int(m.qk_nope_head_dim),
            "head_size": int(m.qk_nope_head_dim + m.qk_rope_head_dim),
            "head_size_v": int(m.v_head_dim),
            "window": (window - 1) if window else None,
        }
    window = getattr(m, "sliding_window", None)
    return {
        "kind": "attention",
        "num_heads": int(m.num_heads),
        "num_kv_heads": int(m.num_kv_heads),
        "head_size": int(m.head_size),
        "head_size_v": int(
            getattr(m, "head_size_v", m.head_size) or m.head_size
        ),
        "window": (window - 1) if window else None,
        "sinks": bool(getattr(m, "has_sink", False)),
    }


def inspect_layers(
    model: torch.nn.Module,
    num_layers: int,
    seen: set[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Per decoder layer: the mixer's description and the stored bytes of each weight group."""
    prefix, layers = find_decoder_layers(model, num_layers)
    named = dict(model.named_modules())
    out = []
    seen = set() if seen is None else seen
    for i, layer in enumerate(layers):
        roles = layer_roles(f"{prefix}.{i}", layer)
        entry: dict[str, Any] = {
            "index": i,
            "mixer": describe_mixer(named[roles.mixer])
            if roles.mixer
            else {"kind": "none"},
        }
        entry["projection_bytes"] = sum(
            stored_bytes(named[p], seen) for p in roles.projections
        )
        if roles.experts:
            runner = named[roles.experts]
            routed = getattr(runner, "routed_experts", runner)
            num_experts = int(
                getattr(routed, "global_num_experts", 0)
                or getattr(runner, "global_num_experts", 0)
            )
            shared_bytes = (
                stored_bytes(named[roles.shared_experts], seen)
                if roles.shared_experts
                else 0
            )
            entry.update(
                num_experts=num_experts,
                top_k=int(
                    getattr(routed, "top_k", 0) or getattr(runner, "top_k", 0)
                ),
                expert_bytes=stored_bytes(routed, seen),
                shared_bytes=shared_bytes,
            )
        entry["router_bytes"] = (
            stored_bytes(named[roles.router], seen) if roles.router else 0
        )
        entry["dense_bytes"] = sum(
            stored_bytes(named[p], seen) for p in roles.dense
        )
        entry["other_bytes"] = stored_bytes(
            layer, seen
        )  # what no group above claimed (norms, mixer state)
        out.append(entry)
    return out
