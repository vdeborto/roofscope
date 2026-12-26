"""Label every GPU kernel with the module that launched it.

In eager mode, forward pre/post hooks open and close a `torch.profiler.record_function`
range named ``rs:<label>@<layer>#<invocation>`` around each module of interest. The trace
parser (`roofscope.core.trace`) attributes each kernel to the innermost range that was open when its
launch was issued on the CPU. For each invocation the hooks also record the number of token rows
M and the module's parameter count and bytes per parameter. (Expert counts come from the routing
counter, `routing_counter.py`, which also runs in production.)

Labels (Gemma 4 / DiffusionGemma module names in vLLM; see LABEL_RULES):

    qkv_proj, o_proj, mlp_up, mlp_down, router, moe, attn   per decoder layer
    layer_other         everything else inside a decoder layer (norms, rope, residual adds)
    embed, final_norm, model_other                           outside the layers
    sc_mlp              DiffusionGemma self-conditioning MLP
    lm_head             compute_logits (vocabulary GEMM, softcap)
    sampler             the sampler (for DiffusionGemma also the soft-embedding GEMM)
    step                the rest of the engine step (input preparation, bookkeeping)

Book: Decoding at the Ridge, Measuring a step, Labelling kernels:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/measuring-a-step/#stack-labels
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any

import torch

# (regex on the module's qualified name, label). First match wins.
LABEL_RULES: list[tuple[str, str]] = [
    (r"(^|\.)layers\.(\d+)\.self_attn\.qkv_proj$", "qkv_proj"),
    (r"(^|\.)layers\.(\d+)\.self_attn\.o_proj$", "o_proj"),
    (r"(^|\.)layers\.(\d+)\.self_attn\.attn$", "attn"),
    (r"(^|\.)layers\.(\d+)\.mlp\.gate_up_proj$", "mlp_up"),
    (r"(^|\.)layers\.(\d+)\.mlp\.down_proj$", "mlp_down"),
    (r"(^|\.)layers\.(\d+)\.router$", "router"),
    (r"(^|\.)layers\.(\d+)\.moe$", "moe"),
    (r"(^|\.)layers\.(\d+)$", "layer_other"),
    (r"(^|\.)embed_tokens$", "embed"),
    (r"(^|\.)self_conditioning$", "sc_mlp"),
    (r"(^|\.)model\.norm$", "final_norm"),
    (r"^model$|^model\.model$|^language_model$", "model_other"),
]


def label_of(name: str) -> tuple[str, int] | None:
    """Match a module path against LABEL_RULES and return (label, layer)."""
    for pat, lab in LABEL_RULES:
        mt = re.search(pat, name)
        if mt:
            layer = -1
            nums = re.findall(r"layers\.(\d+)", name)
            if nums:
                layer = int(nums[-1])
            return lab, layer
    return None


@dataclass
class LabelRecorder:
    """Numbers every labelled invocation and keeps one record per invocation (label, layer, token
    rows M, parameter count), written with the point. Disabled outside the profiled window.
    """

    records: dict[int, dict[str, Any]] = field(default_factory=dict)
    counter: itertools.count[int] = field(
        default_factory=lambda: itertools.count(1)
    )
    enabled: bool = True
    handles: list[Any] = field(default_factory=list)
    _open_ranges: list[tuple[Any, Any]] = field(default_factory=list)

    def new(self, label: str, layer: int, **kw: Any) -> int:
        """Allocate an invocation id and record its metadata."""
        i = next(self.counter)
        self.records[i] = {"label": label, "layer": layer, **kw}
        return i

    def drain(self) -> dict[int, dict[str, Any]]:
        """Return and clear all recorded invocations."""
        out, self.records = self.records, {}
        return out

    def close_open(self) -> None:
        """Close any profiler ranges left open after an exception in forward()."""
        while self._open_ranges:
            mod, rf = self._open_ranges.pop()
            stack = getattr(mod, "_rs_stack", None)
            if stack:
                stack.pop()
            rf.__exit__(None, None, None)

    def remove_hooks(self) -> None:
        """Detach every forward hook registered through this recorder."""
        self.close_open()
        while self.handles:
            self.handles.pop().remove()


def _first_tensor(args: tuple, kwargs: dict) -> torch.Tensor | None:
    for a in list(args) + list(kwargs.values()):
        if isinstance(a, torch.Tensor):
            return a
    return None


def _params(mod: torch.nn.Module) -> tuple[int, float]:
    """Parameters owned by the module (recursively) and their mean bytes per element."""
    n = b = 0
    for p in mod.parameters(recurse=True):
        n += p.numel()
        b += p.numel() * p.element_size()
    return n, (b / n if n else 0.0)


#: Labels of modules outside the decoder layers (by name: they have no common class)
MODEL_LEVEL_RULES: list[tuple[str, str]] = [
    (r"(^|\.)embed_tokens$", "embed"),
    (r"(^|\.)self_conditioning$", "sc_mlp"),  # DiffusionGemma
    (r"(^|\.)(norm|norm_f|ln_f|final_layernorm)$", "final_norm"),
]


def module_label_map(
    model: torch.nn.Module, num_layers: int | None
) -> dict[str, tuple[str, int]]:
    """Module path -> (label, layer) for every module to hook.

    With `num_layers`, the labels inside the decoder layers come from vLLM's building blocks
    (`walk.module_labels`), which works for any model, and the model-level modules from
    `MODEL_LEVEL_RULES`. Without it, the Gemma 4 name rules `LABEL_RULES` are used.
    """
    if num_layers is None:
        return {
            name: lab
            for name, _ in model.named_modules()
            if (lab := label_of(name)) is not None
        }
    from roofscope.engine.vllm.walk import module_labels

    labels = module_labels(model, num_layers)
    for name, _ in model.named_modules():
        if name in labels:
            continue
        for pattern, label in MODEL_LEVEL_RULES:
            if re.search(pattern, name) and "layers." not in name:
                labels[name] = (label, -1)
                break
    return labels


def instrument_model(
    model: torch.nn.Module, rec: LabelRecorder, num_layers: int | None = None
) -> int:
    """Register labelling hooks on every module of `module_label_map`. Returns the count."""
    labels = module_label_map(model, num_layers)
    count = 0
    for name, mod in model.named_modules():
        if name not in labels:
            continue
        label, layer = labels[name]
        nparams, bpp = (
            _params(mod)
            if label not in ("layer_other", "model_other")
            else (0, 0.0)
        )
        _attach(mod, rec, label, layer, nparams, bpp, {})
        count += 1
    return count


def _attach(
    mod,
    rec: LabelRecorder,
    label: str,
    layer: int,
    nparams: int,
    bpp: float,
    extra: dict,
) -> None:
    def pre(m, args, kwargs):
        if not rec.enabled:
            return
        x = _first_tensor(args, kwargs)
        M = int(x.shape[0]) if x is not None and x.dim() >= 1 else 0
        inv = rec.new(label, layer, M=M, params=nparams, bpp=bpp, **extra)
        rf = torch.profiler.record_function(f"rs:{label}@{layer}#{inv}")
        rf.__enter__()
        m._rs_stack = getattr(m, "_rs_stack", [])
        m._rs_stack.append((rf, inv))
        rec._open_ranges.append((m, rf))

    def post(m, args, kwargs, out):
        stack = getattr(m, "_rs_stack", None)
        if not stack:
            return
        rf, _ = stack.pop()
        if rec._open_ranges and rec._open_ranges[-1][1] is rf:
            rec._open_ranges.pop()
        rf.__exit__(None, None, None)

    rec.handles.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
    rec.handles.append(mod.register_forward_hook(post, with_kwargs=True))


class Labelled:
    """Wrap a callable (compute_logits, the sampler) in a labelled range."""

    def __init__(self, fn, rec: LabelRecorder, label: str):
        self._fn, self._rec, self._label = fn, rec, label

    def __call__(self, *args, **kwargs):
        """Invoke the wrapped callable inside a labelled profiler range."""
        if not self._rec.enabled:
            return self._fn(*args, **kwargs)
        x = _first_tensor(args, kwargs)
        M = int(x.shape[0]) if x is not None and x.dim() >= 1 else 0
        cols = int(x.shape[-1]) if x is not None and x.dim() >= 2 else 0
        inv = self._rec.new(self._label, -1, M=M, cols=cols)
        with torch.profiler.record_function(f"rs:{self._label}@-1#{inv}"):
            return self._fn(*args, **kwargs)

    def __getattr__(self, k):
        return getattr(self._fn, k)
