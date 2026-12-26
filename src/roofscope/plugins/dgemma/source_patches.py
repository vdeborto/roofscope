"""Source edits of the installed vLLM 0.28 wheel, for DiffusionGemma.

    flags    keep DiffusionGemma's per-request causal flags in a persistent int32 buffer, so a
             replayed full CUDA graph reads the live flags (upstream since vLLM 0.32.0).
    window   FlashAttention 4 (CuTe, SM90) keeps the window's KV-block range for kernels
             compiled with a local window when a sequence is bidirectional, instead of visiting
             every block of the cache and masking them.
    hd512    FA4 tiles for head dimension 512 on SM90 (64 x 32 tiles, two K/V stages).

These edit source files of the installed wheel, so they must run before vLLM is imported; each
fix can be switched on alone, so that its effect is measured before and after. `restore_all` puts
the original files back.

Book: Decoding at the Ridge, Engine defects:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/engine-defects/
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any


def _drop_bytecode(p: Path) -> None:
    """Delete cached bytecode of a patched module. The wheel's .pyc files may be compiled with
    unchecked-hash invalidation, in which case Python would keep running the unpatched code.
    """
    cache = p.parent / "__pycache__"
    for f in cache.glob(p.stem + ".*.pyc"):
        f.unlink()


def _pkg_file(mod: str, rel: str) -> Path:
    spec = importlib.util.find_spec(mod)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"package {mod} not found")
    return Path(next(iter(spec.submodule_search_locations))) / rel


def _backup(p: Path) -> None:
    """Save a one-time backup of a wheel file before the first edit."""
    bak = p.with_suffix(p.suffix + ".roofscope.bak")
    if not bak.exists():
        bak.write_bytes(p.read_bytes())


def restore_all() -> list[str]:
    """Restore any vLLM wheel files backed up by source patches."""
    restored = []
    for rel in (
        "model_executor/models/diffusion_gemma.py",
        "vllm_flash_attn/cute/flash_fwd_sm90.py",
        "vllm_flash_attn/cute/interface.py",
    ):
        try:
            p = _pkg_file("vllm", rel)
        except RuntimeError:
            continue
        bak = p.with_suffix(p.suffix + ".roofscope.bak")
        if bak.exists():
            p.write_bytes(bak.read_bytes())
            bak.unlink()
            _drop_bytecode(p)
            restored.append(str(p))
    return restored


def patch_flags() -> str:
    """Patch DiffusionGemma to allocate _causal_buf as int32."""
    p = _pkg_file("vllm", "model_executor/models/diffusion_gemma.py")
    s = p.read_text()
    old = "self._causal_buf = torch.zeros(\n            self.max_num_reqs, dtype=torch.bool, device=device\n        )"
    new = "self._causal_buf = torch.zeros(\n            self.max_num_reqs, dtype=torch.int32, device=device\n        )"
    if new in s:
        _drop_bytecode(p)
        return "flags: already int32"
    if s.count(old) != 1:
        raise RuntimeError(
            "flags: allocation of _causal_buf not found exactly once"
        )
    _backup(p)
    p.write_text(s.replace(old, new))
    _drop_bytecode(p)
    return f"flags: patched {p}"


def check_causal_buffer(runner: Any) -> None:
    """With the `flags` fix, DiffusionGemma's persistent causal-flag buffer must be int32 (the dtype
    the attention kernel reads), else replayed graphs read stale flags.
    """
    buf = getattr(getattr(runner, "model_state", None), "_causal_buf", None)
    if buf is None:
        raise RuntimeError(
            "flags fix requested but runner.model_state._causal_buf was not found"
        )
    if str(buf.dtype) != "torch.int32":
        raise RuntimeError(
            f"flags fix requested but _causal_buf is {buf.dtype}"
        )


def patch_window() -> str:
    """Patch FA4 SM90 to keep local window bounds in bidirectional passes."""
    p = _pkg_file("vllm", "vllm_flash_attn/cute/flash_fwd_sm90.py")
    s = p.read_text()
    marker = (
        "if const_expr(self._mDynamicCausal is not None and not self.is_local):"
    )
    if s.count(marker) == 2:
        _drop_bytecode(p)
        return "window: already patched"
    # The two sites that override the block range: the K/V producer and the MMA consumer.
    pat = re.compile(
        r"if const_expr\(self\._mDynamicCausal is not None\):\n"
        r"(?=\s+(psc_producer = self\._mDynamicCausal\[batch_idx\]|# Per-sequence causal: psc == 0))"
    )
    s2, n = pat.subn(marker + "\n", s)
    if n != 2:
        raise RuntimeError(f"window: expected 2 override sites, found {n}")
    _backup(p)
    p.write_text(s2)
    _drop_bytecode(p)
    return f"window: patched {p} (2 sites)"


def patch_hd512() -> str:
    """Head dimension 512 on SM90: 64x32 tiles, probabilities in registers, two K/V stages (FA4
    uses 64x64 tiles through shared memory with one stage). Isolated: +5% to +14%, outputs equal to
    the default within bf16 rounding.
    """
    p = _pkg_file("vllm", "vllm_flash_attn/cute/interface.py")
    s = p.read_text()
    old_tile = """    else: # 512
        tile_n = 64
        return FwdConfig(64, tile_n, False, True)"""
    new_tile = """    else: # 512
        return FwdConfig(64, 32, True, True)  # roofscope hd512 patch"""
    old_st = (
        "num_stages=1 if any(d > 256 for d in [head_dim, head_dim_v]) else 2,"
    )
    new_st = (
        "num_stages=2 if (tile_n <= 32 and max(head_dim, head_dim_v) <= 512) "
        "else (1 if any(d > 256 for d in [head_dim, head_dim_v]) else 2),"
    )
    if "roofscope hd512 patch" in s:
        _drop_bytecode(p)
        return "hd512: already patched"
    if s.count(old_tile) != 1:
        raise RuntimeError("hd512: tile rule not found")
    if s.count(old_st) != 1:
        raise RuntimeError("hd512: stage rule not found")
    _backup(p)
    p.write_text(s.replace(old_tile, new_tile).replace(old_st, new_st))
    _drop_bytecode(p)
    return f"hd512: patched {p}"
