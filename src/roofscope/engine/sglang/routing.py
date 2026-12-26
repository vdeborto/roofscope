"""Expert routing recorded inside SGLang's decode CUDA graph.

The histogram `counts[step, layer, expert]` and its Triton kernels are those of the vLLM engine
(`roofscope.engine.vllm.routing_counter`): each MoE layer adds 1 to counts[step, layer, e] for every
(token, choice) that picked expert e, and the last MoE layer of a pass advances a device-side step
index. Only the hook differs. SGLang hands every top-k selection to one process-wide *routed-experts
capturer* (`capture_routed_experts_if_allowed` in `layers/moe/topk.py`), which is called inside
the forward pass and is therefore captured into the decode graph.
`install` puts roofscope's recorder in that slot. It must run after the `ModelRunner` is built
(its constructor installs SGLang's own capturer, `None` unless `--enable-return-routed-experts`)
and before `init_cuda_graphs`, so that the recorder's kernels are part of every captured graph.

SGLang calls the capturer with keyword arguments (`layer_id=`, `topk_indices=`) and calls
`on_forward_end` after every forward pass; `RoutingCapturer` adapts the vLLM recorder to that
interface. Two top-k paths bypass the capturer: the `triton_kernel` MoE runner (routing metadata
instead of ids) and runners that route inside their own kernel (`flashinfer_trtllm` on Blackwell).
`check_bound` detects them after the first pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from roofscope.engine.sglang.walk import EXPERT_CLASSES, module_infos


@dataclass(frozen=True)
class MoeLayout:
    """Where the routed experts are: the global indices of the MoE layers and the expert count."""

    layer_ids: tuple[int, ...]
    num_experts: int

    @property
    def num_layers(self) -> int:
        """Compact number of MoE layers (no empty rows for dense layers)."""
        return len(self.layer_ids)


def moe_layout(model: Any) -> MoeLayout | None:
    """The MoE layers of a loaded SGLang model, or None for a dense model.

    The expert count is that of the routed experts: `FusedMoE.num_experts` also counts the shared
    experts some models fuse into the same weights, which the router never selects (their ids are
    appended after the capture).
    """
    named = dict(model.named_modules())
    experts = [
        named[path] for path, cls in module_infos(model) if cls & EXPERT_CLASSES
    ]
    if not experts:
        return None
    counts = {
        int(getattr(m, "_num_global_routed", m.num_experts)) for m in experts
    }
    if len(counts) != 1:
        raise RuntimeError(
            f"routing: MoE layers disagree on the number of routed experts: {sorted(counts)}"
        )
    ids = [int(m.layer_id) for m in experts]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"routing: duplicate MoE layer_ids: {ids}")
    return MoeLayout(tuple(sorted(ids)), counts.pop())


def install(model: Any) -> tuple[Any | None, str]:
    """Install the recorder as SGLang's routed-experts capturer. Returns (recorder, log line);
    the recorder is None for a dense model.
    """
    from sglang.srt.state_capturer.routed_experts import (
        set_global_experts_capturer,
    )

    from roofscope.engine.vllm import routing_counter

    layout = moe_layout(model)
    if layout is None:
        return None, "routing: no FusedMoE layer, nothing to record"

    slot_of = {lid: idx for idx, lid in enumerate(layout.layer_ids)}

    class RoutingCapturer(routing_counter.RoutingHistogram):
        """The vLLM recorder behind SGLang's capturer interface."""

        def capture(self, layer_id: int, topk_indices: Any) -> None:  # type: ignore[override]
            super().capture(slot_of[int(layer_id)], topk_indices)

        def on_forward_end(self, **_: Any) -> None:
            """SGLang reads routed experts back per request here; the histogram is read per
            window instead (`read`), so nothing is returned.
            """
            return None

        def destroy(self) -> None:
            """Called by SGLang at shutdown; the recorder holds only device tensors."""

    recorder = RoutingCapturer(
        layout.num_layers, layout.num_experts, layer_ids=list(layout.layer_ids)
    )
    recorder.last_layer = layout.num_layers - 1
    set_global_experts_capturer(recorder)
    return recorder, (
        f"routing: capturer installed on {len(layout.layer_ids)} MoE layers "
        f"(ids {layout.layer_ids[0]}..{layout.layer_ids[-1]}), {layout.num_experts} experts"
    )


def check_bound(recorder: Any, steps_run: int) -> None:
    """Refuse a run whose MoE runner bypassed the capturer: after `steps_run` passes since the last
    reset, the step index must equal `steps_run`.
    """
    import torch

    torch.cuda.synchronize()
    n = int(recorder.step.item())
    if n != steps_run:
        raise RuntimeError(
            f"routing: {n} passes recorded after {steps_run} forward passes; the MoE runner "
            "does not call SGLang's routed-experts capturer (try moe_backend: triton)"
        )
