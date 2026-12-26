"""The structure of a model as the engine loads it.

    python -m roofscope.engine.vllm.inspect MODEL_ID '{"quantization": "fp8"}'

builds the engine with `load_format="dummy"` (random weights: the checkpoint is not downloaded,
only its config and tokenizer), walks the loaded model (`walk.py`) and prints, as its last line,
`RESULT <json>` with:

- per decoder layer, the token mixer's kind and shapes and the stored bytes of each weight group
  (projections, dense MLP, router, routed experts, shared experts, the rest);
- the bytes of the embedding table and of the vocabulary head, and whether they are one tensor;
- the module labels the hooks would use, per layer, so that a missed module shows up before any
  measurement.

`roofscope.core.hf_structure.with_measured_bytes` combines this with the structure derived from the
config: the config gives the parameter counts, the engine the stored bytes, and the two must agree
on every layer's kind and shapes.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any


def inspect(model_id: str, engine_args: dict[str, Any]) -> dict[str, Any]:
    """Load model_id with dummy weights and inspect layers and weight bytes."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import vllm
    from vllm import LLM  # type: ignore[attr-defined]

    from roofscope.engine.vllm import walk
    from roofscope.engine.vllm.bench import _engine_parts

    kw: dict[str, Any] = dict(
        model=model_id,
        load_format="dummy",
        enforce_eager=True,
        max_model_len=4096,
        max_num_seqs=1,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
    )
    kw.update(engine_args)
    llm = LLM(**kw)
    _, runner = _engine_parts(llm)
    if runner is None:
        raise RuntimeError(
            "no model runner in this process (is vLLM running the engine core in a child process?)"
        )
    model = runner.model
    hf = llm.llm_engine.vllm_config.model_config.hf_text_config
    num_layers = int(hf.num_hidden_layers)
    seen: set[tuple[int, int]] = set()
    layers = walk.inspect_layers(model, num_layers, seen=seen)
    named = dict(model.named_modules())
    embedding = next(
        (
            m
            for m in named.values()
            if "VocabParallelEmbedding" in walk.class_names(m)
            and "ParallelLMHead" not in walk.class_names(m)
        ),
        None,
    )
    head = next(
        (m for m in named.values() if "ParallelLMHead" in walk.class_names(m)),
        None,
    )
    embedding_bytes = (
        walk.stored_bytes(embedding, seen) if embedding is not None else 0
    )
    emb_w = getattr(embedding, "weight", None)
    head_w = getattr(head, "weight", None)
    head_bytes = walk.stored_bytes(head, seen) if head is not None else 0
    tied = head is not None and (
        (
            emb_w is not None
            and head_w is not None
            and emb_w.data_ptr() == head_w.data_ptr()
        )
        or head_bytes == 0
    )
    labels = walk.module_labels(model, num_layers)
    by_layer: dict[int, dict[str, int]] = {}
    for label, layer in labels.values():
        by_layer.setdefault(layer, {}).setdefault(label, 0)
        by_layer[layer][label] += 1
    return {
        "model": model_id,
        "vllm": getattr(vllm, "__version__", "unknown"),
        "engine_args": {k: v for k, v in kw.items() if k != "model"},
        "num_layers": num_layers,
        "layers": layers,
        "embedding_bytes": embedding_bytes,
        "head_bytes": head_bytes,
        "tied": tied,
        "labels_per_layer": [by_layer.get(i, {}) for i in range(num_layers)],
        # every labelled module of the first layer of each mixer kind, to check the roles by eye
        "label_paths": _first_layer_of_each_kind(labels, layers),
    }


def _first_layer_of_each_kind(
    labels: dict[str, tuple[str, int]], layers: list[dict[str, Any]]
) -> dict[str, dict[str, str]]:
    first: dict[str, int] = {}
    for layer in layers:
        first.setdefault(layer["mixer"]["kind"], layer["index"])
    return {
        kind: {
            path: label
            for path, (label, i) in sorted(labels.items())
            if i == index
        }
        for kind, index in first.items()
    }


def main() -> None:
    """CLI entry point: inspect a model and print RESULT <json>."""
    model_id = sys.argv[1]
    engine_args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    print(
        "RESULT " + json.dumps(inspect(model_id, engine_args), default=str),
        flush=True,
    )


if __name__ == "__main__":
    main()
