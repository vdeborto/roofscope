"""Optional changes to the engine: defect fixes and faster kernels.

roofscope measures the engine as it is; a plugin changes it, by name, so that a measurement says
exactly which changes it ran with (every run records its plugin list). The plugins here are the
book's engine work on DiffusionGemma: fixes of three defects of vLLM 0.28, and two kernels:

    flags        DiffusionGemma: live causal flags under full CUDA graphs
    window       FlashAttention 4: keep the window's KV-block range in bidirectional passes
    hd512        FlashAttention 4: head-dimension-512 tiles on SM90
    sampler      DiffusionGemma: one-sweep softcap and sampling kernel
    moe_ws       DiffusionGemma's experts: two fused Triton kernels
    attn512      head-dimension-512 attention on a pair of CTAs

Every plugin's `install` receives the run's decoder mode ('ar' or 'td'), so that a plugin meant for
one decoder can decline the other and say so. A plugin runs at one of two **stages**: `source`
plugins edit files of the installed wheel and run before vLLM is imported; `runtime` plugins
replace functions or classes and run after the import, before the engine is built. `apply` runs the
plugins of one stage in a fixed order and returns one log line per plugin.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

Stage = Literal["source", "runtime"]


@dataclass(frozen=True)
class Plugin:
    """Registered engine plugin with its stage and installer callable."""

    name: str
    stage: Stage
    summary: str
    install: Callable[[str], str]  # mode -> log line


def _flags(mode: str) -> str:
    if mode != "td":
        return "flags: AR run, not installed"
    from roofscope.plugins.dgemma.source_patches import patch_flags

    return patch_flags()


def _window(mode: str) -> str:
    if mode != "td":
        return "window: AR run, not installed"
    from roofscope.plugins.dgemma.source_patches import patch_window

    return patch_window()


def _hd512(mode: str) -> str:
    if mode != "td":
        return "hd512: AR run, not installed"
    from roofscope.plugins.dgemma.source_patches import patch_hd512

    return patch_hd512()


def _sampler(mode: str) -> str:
    if mode != "td":
        return "sampler: AR run, not installed"
    from roofscope.plugins.dgemma import sampler

    return sampler.install()


def _moe_ws(mode: str) -> str:
    from roofscope.plugins.moe_ws import install

    return install.install(mode)


def _attn512(mode: str) -> str:
    if mode != "td":
        return "attn512: AR run, not installed"
    from roofscope.plugins.attn512 import install

    return install.install()


REGISTRY: dict[str, Plugin] = {
    p.name: p
    for p in (
        Plugin(
            "flags",
            "source",
            "DiffusionGemma: live causal flags under full CUDA graphs",
            _flags,
        ),
        Plugin(
            "window",
            "source",
            "FA4: window KV-block range in bidirectional passes",
            _window,
        ),
        Plugin(
            "hd512", "source", "FA4: head-dimension-512 tiles on SM90", _hd512
        ),
        Plugin(
            "sampler",
            "runtime",
            "DiffusionGemma: one-sweep softcap and sampling",
            _sampler,
        ),
        Plugin(
            "attn512",
            "runtime",
            "paired-CTA head-dimension-512 attention",
            _attn512,
        ),
        Plugin(
            "moe_ws",
            "runtime",
            "DiffusionGemma experts: two fused Triton kernels",
            _moe_ws,
        ),
    )
}


def validate(names: Sequence[str]) -> None:
    """Raise ValueError if any plugin name is not in REGISTRY."""
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise ValueError(
            f"unknown plugins {unknown}; known: {sorted(REGISTRY)}"
        )


def apply(names: Sequence[str], stage: Stage, mode: str) -> list[str]:
    """Install the named plugins of one stage, in registry order; returns their log lines."""
    validate(names)
    return [
        p.install(mode)
        for p in REGISTRY.values()
        if p.stage == stage and p.name in names
    ]
