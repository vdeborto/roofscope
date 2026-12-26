"""Which GPU a run actually got.

A cloud provider may serve a request on another GPU than asked (Modal has served "H100" requests on
H200s). Every GPU entry point therefore checks the device name against the GPU its
config names before measuring anything.
"""

from __future__ import annotations

import os
import re
import subprocess


def _first_visible_gpu() -> str | None:
    """First CUDA device id from CUDA_VISIBLE_DEVICES, if set."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis:
        return None
    first = vis.split(",")[0].strip()
    return first or None


def gpu_name() -> str:
    """The active GPU's name as nvidia-smi reports it ('NVIDIA H100 80GB HBM3')."""
    cmd = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu_id = _first_visible_gpu()
    if gpu_id is not None:
        cmd.extend(["-i", gpu_id])
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip()


def matches(expected: str, name: str) -> bool:
    """Whether a device name is the GPU `expected` names (h200, h100, b200, a100): the model as a
    whole word, so that a GH200 is not an H200.
    """
    return (
        re.search(rf"\b{re.escape(expected.upper())}\b", name.upper())
        is not None
    )


def require(expected: str | None) -> str:
    """The device name; raises when it is not the expected GPU."""
    name = gpu_name()
    if expected and not matches(expected, name):
        raise RuntimeError(f"asked for {expected}, this machine has {name!r}")
    return name
