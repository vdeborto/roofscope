"""Which cost model describes a measured run.

The accounting needs, for every run, the cost-model description of its model (`costmodel.Model`)
and its decoder. `resolve` returns them from the run's model id and decoder mode:

- the book's two models have hand-built descriptions (`costmodel.gemma4_26b`), which the book's
  numbers are computed with;
- any other model is a layer-by-layer `Structure` derived from its Hugging Face `config.json`
  (`roofscope.core.hf_structure`), with the stored weight bytes the engine measured
  (`roofscope.engine.vllm.inspect`) when a matching inspection file exists.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from roofscope.core import costmodel as cm
from roofscope.core.decoders import DECODERS, CostModel, Decoder

#: Models whose cost-model description is built by hand, as in the book.
BUILT_IN: dict[str, tuple[str, bool]] = {
    # model id -> (name, self-conditioning)
    "google/gemma-4-26B-A4B-it": ("gemma-4-26B-A4B-it", False),
    "google/diffusiongemma-26B-A4B-it": ("diffusiongemma-26B-A4B-it", True),
}


#: Where `modal_app.py::inspect` writes the engine's view of each model.
DEFAULT_STRUCTURES = (
    Path(__file__).resolve().parent / "resources" / "structures"
)

log = logging.getLogger("roofscope.models")


def _load_hf_config(model_id: str, revision: str | None) -> dict[str, Any]:
    local = Path(model_id)
    if local.is_dir():
        cfg_file = local / "config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(
                f"no config.json in local model directory {local}"
            )
        return json.loads(cfg_file.read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(
        Path(
            hf_hub_download(model_id, "config.json", revision=revision)
        ).read_text()
    )


def _inspection_matches(
    inspection: dict[str, Any], weights: str | None, fp8_checkpoint: bool
) -> bool:
    if weights is None:
        return True
    want_online_fp8 = weights == "fp8" and not fp8_checkpoint
    got_quant = (inspection.get("engine_args") or {}).get("quantization")
    return (got_quant == "fp8") == want_online_fp8


def resolve(
    model_id: str,
    mode: str,
    structures: Path | None = None,
    revision: str | None = None,
    weights: str | None = None,
) -> tuple[CostModel, Decoder]:
    """The cost-model description and the decoder of a run.

    Args:
        model_id: Hugging Face repository id or local model directory.
        mode: Decoder mode ('ar' or 'td').
        structures: Directory holding engine inspection JSONs.
        revision: Optional Hugging Face commit hash for `config.json`.
        weights: Optional weight precision ('checkpoint' or 'fp8'). When given,
            measured bytes from an inspection file are applied only if the
            inspection's quantization matches `weights`.

    Returns:
        `(model, decoder)` pair for the cost model.
    """
    decoder = DECODERS[mode]
    if model_id in BUILT_IN:
        name, self_cond = BUILT_IN[model_id]
        return cm.gemma4_26b(name, self_cond=self_cond), decoder
    from roofscope.core.hf_structure import (
        structure_from_hf_config,
        with_measured_bytes,
    )

    config = _load_hf_config(model_id, revision)
    structure = structure_from_hf_config(config, model_id)
    root = structures or DEFAULT_STRUCTURES
    stem = model_id.replace("/", "__")
    candidates = (
        [root / f"{stem}__{weights}.json", root / f"{stem}.json"]
        if weights
        else [root / f"{stem}.json"]
    )
    chosen = next((p for p in candidates if p.exists()), None)
    if chosen is not None:
        inspection = json.loads(chosen.read_text())
        if _inspection_matches(inspection, weights, structure.fp8_checkpoint):
            structure = with_measured_bytes(structure, inspection)
        else:
            got_q = (inspection.get("engine_args") or {}).get("quantization")
            log.warning(
                "%s: skipping engine inspection %s (quantization=%r does not match weights=%r); "
                "using config.json estimates",
                model_id,
                chosen.name,
                got_q,
                weights,
            )
    else:
        log.warning(
            "%s: no engine inspection in %s; weight bytes are estimated from config.json",
            model_id,
            root,
        )
    return structure, decoder
