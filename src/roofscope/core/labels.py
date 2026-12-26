"""Labelling the kernels of a production step with the module that launched them.

In production the engine replays every forward pass from a CUDA graph. The profiler then sees each
kernel, its name, its launch shape and its duration, but not which module of the model launched
it: all kernels of a graph inherit the range of the graph launch (`roofscope.core.trace`). In eager
mode, by contrast, every module call runs inside a labelled range, so every kernel has a label.

roofscope therefore reruns each measured point in eager mode and carries the labels over: a graph kernel takes the label of the eager kernel with the same name,
grid and block, counted in order of occurrence within the step. The FP8 GEMM, for instance,
serves several modules in one layer; its first occurrence is `qkv_proj`, its second `o_proj`.

Kernels with no eager counterpart get a fallback:

- the most common label of eager kernels with the same name (launch shapes can differ);
- `fused_elementwise` for kernels `torch.compile` generated (`triton_*`), which have no eager
  counterpart and count as outside the model;
- the router, for an unmatched GEMM or reduction that runs just before the experts (the AR
  router's split-K GEMM, whose launch shape changes with the batch);
- the label of the eager kernels with the same block size whose names share the first
  `FAMILY_PREFIX` characters (not for PyTorch's generic elementwise kernels): the same kernel with another tile or template choice (hence
  possibly another grid), which graph
  mode can make (FlashAttention splitting a long context's keys into chunks; FlashInfer's
  autotuned MoE GEMMs on Blackwell);
- for an unmatched FlashAttention combine kernel (the second kernel of a split-KV attention),
  the label of the attention kernel before it;
- last, for GEMMs, by position: the graph step's kernel names are aligned with the eager step's
  (`difflib.SequenceMatcher`); in a block that differs between the two, next to kernels that
  match exactly, and holds as many GEMMs in both, the GEMMs correspond in order (torch.compile
  fuses elementwise kernels, never GEMMs), and an unmatched one takes its counterpart's label. This covers kernels whose names differ entirely, such as the
  cuBLAS algorithms (`nvjet_*`) that cuBLAS may choose differently in each process;
- `unmatched` otherwise, whose time is reported.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from roofscope.core.decoders import CostModel
from roofscope.core.structure import Structure
from roofscope.core.trace import GEMM_RE, Kernel


def refine_label(k: Kernel, model: CostModel) -> str:
    """Split the coarse hook labels by layer kind and kernel type.

    - attention kernels become `attn_window`, `attn_global` or `attn_linear` after their layer's mixer;
    - in the vocabulary head, the GEMM is `lm_head` and the rest (softcap, casts) `logits_other`;
    - a GEMM inside DiffusionGemma's sampler is the self-conditioning soft embedding, `sc_softemb`.
    """
    label = k.label
    if k.name.startswith(("memcpy:", "memset:")):
        return "memcpy"
    if label == "attn":
        return attention_label(model, k.layer)
    if label == "lm_head":
        return "lm_head" if k.is_gemm else "logits_other"
    if label == "sampler" and k.is_gemm:
        return "sc_softemb"
    return label


def attention_label(model: CostModel, layer: int) -> str:
    """`attn_window`, `attn_global` or `attn_linear` (linear attention, state-space mixers) for
    the token mixer of a layer; unknown layers count as global attention.
    """
    if not 0 <= layer < model.L:
        return "attn_global"
    if isinstance(model, Structure):
        mixer = model.layers[layer].mixer
        if mixer.kind == "linear":
            return "attn_linear"
        return "attn_window" if mixer.is_window else "attn_global"
    return (
        "attn_window"
        if model.layers[layer].attn == "sliding"
        else "attn_global"
    )


#: Labels of roofscope's own kernels (the routing counter), excluded from every component.
INSTRUMENTATION = "instr"


#: Characters of a kernel name that identify its family (template and tile choices come later)
FAMILY_PREFIX = 48


def _is_plain_gemm(name: str) -> bool:
    """A GEMM kernel, not attention (FlashAttention's names also contain "cutlass")."""
    return (
        bool(GEMM_RE.search(name))
        and "flash" not in name.lower()
        and "fmha" not in name.lower()
    )


#: PyTorch's generic kernels, whose name prefix does not identify the operation
GENERIC_PREFIXES = (
    "void at::native::",
    "at::native::",
    "voidvectorized_elementwise_kernel",
    "voidunrolled_elementwise_kernel",
    "voidelementwise_kernel",
)


_TILE = re.compile(
    r"_t\d+x\d+"
)  # the tile spec of TensorRT-LLM / FlashInfer kernel names


def _family(k: Kernel) -> tuple[tuple[int, ...], str]:
    """Block size and name prefix: the first FAMILY_PREFIX characters, cut before a tile spec."""
    tile = _TILE.search(k.name)
    return (
        k.block,
        k.name[: min(FAMILY_PREFIX, tile.start() if tile else FAMILY_PREFIX)],
    )


class Labeler:
    """Labels graph-mode steps from one eager reference run of the same point."""

    def __init__(
        self, eager_kernels: Sequence[Kernel] | None, model: CostModel
    ) -> None:
        self.model = model
        steps: dict[int, list[Kernel]] = defaultdict(list)
        # label time per (block size, name prefix): one kernel family with other tile choices
        self.by_family: dict[tuple[tuple[int, ...], str], dict[str, float]] = (
            defaultdict(lambda: defaultdict(float))
        )
        # label time per kernel name, for kernels whose launch shape differs between the runs
        self.majority_by_name: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for k in eager_kernels or []:
            if k.instr or k.step < 0:
                continue
            steps[k.step].append(k)
            self.majority_by_name[k.name][refine_label(k, model)] += k.dur
            self.by_family[_family(k)][refine_label(k, model)] += k.dur
        # Per-pass-length references (e.g. TD d0/d1/cm have different lengths),
        # plus the longest step as default reference.
        self._references_by_len: dict[
            int,
            tuple[
                dict[tuple[str, tuple[int, ...], tuple[int, ...]], list[str]],
                list[tuple[str, str]],
            ],
        ] = {}
        for step_ks in steps.values():
            ref_map: dict[
                tuple[str, tuple[int, ...], tuple[int, ...]], list[str]
            ] = defaultdict(list)
            ref_seq = [(k.name, refine_label(k, model)) for k in step_ks]
            for k in step_ks:
                ref_map[(k.name, k.grid, k.block)].append(
                    refine_label(k, model)
                )
            self._references_by_len[len(step_ks)] = (ref_map, ref_seq)
        self.reference: dict[
            tuple[str, tuple[int, ...], tuple[int, ...]], list[str]
        ] = defaultdict(list)
        self.reference_step: list[tuple[str, str]] = []
        if steps:
            longest = max(steps.values(), key=len)
            self.reference, self.reference_step = self._references_by_len[
                len(longest)
            ]
        #: microseconds of kernel time by outcome: total, ambiguous, unmatched
        self.stats: dict[str, float] = defaultdict(float)

    def _select_reference(
        self, n_kernels: int
    ) -> tuple[
        dict[tuple[str, tuple[int, ...], tuple[int, ...]], list[str]],
        list[tuple[str, str]],
    ]:
        if not self._references_by_len:
            return self.reference, self.reference_step
        if n_kernels in self._references_by_len:
            return self._references_by_len[n_kernels]
        best_len = min(
            self._references_by_len,
            key=lambda length: (abs(length - n_kernels), -length),
        )
        return self._references_by_len[best_len]

    def _label_by_alignment(
        self,
        ks: list[Kernel],
        out: list[str],
        reference_step: list[tuple[str, str]],
    ) -> None:
        """Align unmatched GEMMs to the eager step's kernel names inside anchored replace blocks."""
        from difflib import SequenceMatcher

        eager_names = [name for name, _ in reference_step]
        matcher = SequenceMatcher(
            None, [k.name for k in ks], eager_names, autojunk=False
        )
        ops = matcher.get_opcodes()
        for n, (op, i1, i2, j1, j2) in enumerate(ops):
            anchored = (n > 0 and ops[n - 1][0] == "equal") or (
                n + 1 < len(ops) and ops[n + 1][0] == "equal"
            )
            if op != "replace" or not anchored:
                continue
            # GEMMs are never fused, so the block's GEMMs correspond one to one,
            # in order, even when torch.compile fused surrounding elementwise ops.
            graph_gemms = [
                i for i in range(i1, i2) if _is_plain_gemm(ks[i].name)
            ]
            eager_gemms = [
                j for j in range(j1, j2) if _is_plain_gemm(eager_names[j])
            ]
            if len(graph_gemms) != len(eager_gemms):
                continue
            for i, j in zip(graph_gemms, eager_gemms, strict=True):
                if out[i] == "unmatched" and reference_step[j][1] not in (
                    "instr",
                    "unmatched",
                ):
                    out[i] = reference_step[j][1]

    @staticmethod
    def _is_instr(k: Kernel) -> bool:
        return (
            k.instr
            or "_rs_routing" in k.name
            or ("_rs_" in k.name and "routing" in k.name)
        )

    def label_step(self, ks: list[Kernel]) -> list[str]:
        """Assign a component label to each kernel in one graph-mode step."""
        non_instr_count = sum(1 for k in ks if not self._is_instr(k))
        reference, reference_step = self._select_reference(non_instr_count)
        # Count only kernels eligible for occurrence-order reference lookup so
        # pre-handled kernels (instr, memcpy, lm_head, sampler) do not shift seen[key].
        counts: Counter[tuple[str, tuple[int, ...], tuple[int, ...]]] = (
            Counter()
        )
        for k in ks:
            if (
                self._is_instr(k)
                or k.name.startswith(("memcpy:", "memset:"))
                or k.label in ("lm_head", "sampler")
            ):
                continue
            counts[(k.name, k.grid, k.block)] += 1
        seen: Counter[tuple[str, tuple[int, ...], tuple[int, ...]]] = Counter()
        out = []
        for k in ks:
            key = (k.name, k.grid, k.block)
            if self._is_instr(k):
                lab = "instr"
            elif k.name.startswith(("memcpy:", "memset:")):
                lab = "memcpy"
            elif k.label in ("lm_head", "sampler"):
                lab = refine_label(k, self.model)
            elif key in reference:
                s = reference[key]
                if counts[key] == len(s):
                    lab = s[seen[key]]
                elif len(set(s)) == 1:
                    lab = s[0]
                else:
                    lab = Counter(s).most_common(1)[0][0]
                    self.stats["ambiguous_us"] += k.dur
                seen[key] += 1
            elif k.name in self.majority_by_name:
                by_label = self.majority_by_name[k.name]
                lab = max(by_label, key=by_label.__getitem__)
            elif k.name.startswith("triton_"):
                lab = "fused_elementwise"
            else:
                lab = "unmatched"
            out.append(lab)
        # Positional alignment resolves unmatched GEMMs before the coarser
        # family-prefix fallback so CUTLASS templates cannot steal another component.
        if "unmatched" in out and reference_step:
            self._label_by_alignment(ks, out, reference_step)
        # Family-prefix fallback for remaining unmatched kernels (changed tiles/splits).
        for i, lab in enumerate(out):
            if lab != "unmatched":
                continue
            k = ks[i]
            if (
                not k.name.startswith(GENERIC_PREFIXES)
                and _family(k) in self.by_family
            ):
                by_label = self.by_family[_family(k)]
                out[i] = max(by_label, key=by_label.__getitem__)
        # A plain GEMM or reduction just before the experts is the router.
        for i, lab in enumerate(out):
            if lab != "unmatched":
                continue
            nm = ks[i].name.lower()
            if not (
                _is_plain_gemm(ks[i].name)
                or "reduce" in nm
                or "splitk" in nm
                or "gemv" in nm
            ):
                continue
            for j in range(i + 1, min(i + 5, len(out))):
                if out[j] != "unmatched":
                    if out[j] == "moe":
                        out[i] = "router"
                    break
        # A split-KV combine kernel finishes the attention call just before it.
        for i, lab in enumerate(out):
            if (
                lab == "unmatched"
                and "Combine" in ks[i].name
                and "flash" in ks[i].name.lower()
            ):
                previous = next(
                    (
                        out[j]
                        for j in range(i - 1, max(i - 4, -1), -1)
                        if out[j].startswith("attn")
                    ),
                    None,
                )
                if previous is not None:
                    out[i] = previous
        for k, lab in zip(ks, out, strict=True):
            if lab == "unmatched":
                self.stats["unmatched_us"] += k.dur
            self.stats["total_us"] += k.dur
        return out
