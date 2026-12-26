"""Driving SGLang's model runner in-process, one forward pass at a time.

`sgl.Engine` runs its scheduler in a subprocess with a free-running event loop, so the caller
cannot run exactly one decode step and stop. roofscope therefore
does what SGLang's own latency benchmark does (`sglang/benchmark/one_batch.py`): it builds a
`ModelRunner` without a scheduler, puts B requests of exactly C prompt tokens in one batch,
prefills them (`one_batch.extend`), and then calls `decode_step` once per engine step. One decode
step is one forward pass over B tokens followed by sampling, with no scheduler bookkeeping, no
detokenisation and no stop checks.

Differences from a served SGLang engine, all deliberate:

- **prefill** is one forward over the B·C prompt tokens, or a few forwards of at most
  `max_num_batched_tokens` tokens whose batches are then merged, instead of the scheduler's chunked
  prefill interleaved with decoding. Prefill is not measured;
- **decode CUDA graphs** are captured at exactly the batch sizes of the run's points
  (`cuda_graph_bs_decode`), so no step is padded to a larger captured size; the prefill graph
  is disabled (prefill is not measured, and capturing it costs time and memory);
- **no overlap scheduler**: the loop launches step i + 1 as soon as step i's sampled tokens exist
  on the GPU, without copying them to the host, which is what SGLang's overlap scheduler achieves
  without the host-side output processing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from roofscope.engine.run_config import RunConfig

#: tokens of context left free beyond the longest request (prompt + generated tokens)
CONTEXT_MARGIN = 64

#: RunConfig fields passed to SGLang's ServerArgs under another name
SERVER_ARG_NAMES = {
    "attention_backend": "attention_backend",
    "quantization": "quantization",
    "kv_cache_dtype": "kv_cache_dtype",
    "moe_backend": "moe_runner_backend",
}


def decode_steps(cfg: RunConfig) -> int:
    """Decode steps per point after the prefill: warm-up, profiled window P and timed window T."""
    return cfg.ar_warm_steps + cfg.ar_profiled_steps + cfg.ar_timed_steps


def server_args_kwargs(cfg: RunConfig) -> dict[str, Any]:
    """Keyword arguments of SGLang's `ServerArgs` for one run.

    The context length covers the longest request of the run (largest C, plus the token sampled at
    prefill and every decode step), and at most `max(B)` requests run at once. `extra_engine_args`
    are SGLang server arguments and override everything else.
    """
    b_max = max(b for b, _ in cfg.points)
    c_max = max(c for _, c in cfg.points)
    kw: dict[str, Any] = {
        "model_path": cfg.model,
        "context_length": c_max + 1 + decode_steps(cfg) + CONTEXT_MARGIN,
        "max_running_requests": b_max,
        "disable_radix_cache": True,
        "random_seed": 1000 * cfg.repeat,
        "disable_prefill_cuda_graph": True,
    }
    if cfg.revision:
        kw["revision"] = cfg.revision
    if cfg.eager:
        kw["disable_cuda_graph"] = True
    else:
        kw["cuda_graph_bs_decode"] = sorted({b for b, _ in cfg.points})
        kw["cuda_graph_max_bs_decode"] = b_max
    for field, name in SERVER_ARG_NAMES.items():
        if getattr(cfg, field):
            kw[name] = getattr(cfg, field)
    kw.update(cfg.extra_engine_args)
    return kw


def prefill_groups(batch: int, context: int, max_tokens: int) -> list[range]:
    """Request indices of each prefill forward: as many requests as fit in `max_tokens` prompt
    tokens, and at least one.
    """
    per_group = max(1, max_tokens // context)
    return [
        range(i, min(i + per_group, batch)) for i in range(0, batch, per_group)
    ]


def load(
    cfg: RunConfig, before_graphs: Callable[[Any], None]
) -> tuple[Any, Any]:
    """A `ModelRunner` with its KV cache and attention backends, as `one_batch.load_model` builds
    it on a single GPU. `before_graphs(runner)` runs right before the CUDA graphs are captured,
    which is the last moment to put work inside them (the routing recorder). Returns the runner
    and the resolved server arguments.
    """
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.configs.hybrid_arch import mambaish_config
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed import bootstrap
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp4_utils import (
        initialize_fp4_gemm_config,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        initialize_fp8_gemm_config,
    )
    from sglang.srt.layers.quantization.unquant import (
        initialize_bf16_gemm_config,
    )
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.runtime_context import (
        SpawnRanks,
        get_device,
        get_model,
        publish,
        spawn_world_rank,
    )
    from sglang.srt.server_args import PortArgs, ServerArgs

    server_args = ServerArgs(**server_args_kwargs(cfg))
    server_args.resolve_once()
    _set_envs_and_config(server_args)
    port_args = PortArgs.init_new(server_args)
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0),
            gpu_id=0,
        ),
    )
    for initialize in (
        initialize_moe_config,
        initialize_fp8_gemm_config,
        initialize_bf16_gemm_config,
        initialize_fp4_gemm_config,
    ):
        initialize()
    model_config = ModelConfig.from_server_args(server_args)
    bootstrap.init_parallel_runtime(
        server_args=server_args,
        device=get_device().device,
        dist_port=port_args.nccl_port,
    )
    bootstrap.init_layer_runtime(model_config=model_config)
    runner = ModelRunner(
        model_config=model_config,
        mem_fraction_static=resolving_view(server_args).mem_fraction_static,
        gpu_id=0,
        nccl_port=port_args.nccl_port,
        server_args=server_args,
    )
    overlapped_load = get_model().is_startup_weight_load_overlap
    if overlapped_load:
        runner.start_startup_weight_load()
    runner.alloc_memory_pool()
    runner.init_attention_backends()
    if mambaish_config(runner.model_config) is not None:
        # the scheduler normally sets this backend up; there is no scheduler here
        from sglang.kernels.ops.mamba.triton_ops import (
            initialize_mamba_selective_state_update_backend,
        )

        initialize_mamba_selective_state_update_backend(server_args)
    before_graphs(runner)
    runner.init_cuda_graphs()
    if overlapped_load:
        runner.finalize_startup_weight_load()
    return runner, server_args


def make_requests(
    prompts: Sequence[Sequence[int]], tag: str, max_new_tokens: int
) -> list[Any]:
    """One SGLang request per prompt: sampled at temperature 1 and never stopped by an end of
    sequence, as in the vLLM engine. The fields set after construction are those `one_batch.py`
    sets for a request that is prefilled from its first token.
    """
    from array import array

    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(
        temperature=1.0, max_new_tokens=max_new_tokens, ignore_eos=True
    )
    reqs = []
    for i, ids in enumerate(prompts):
        req = Req(
            rid=f"{tag}-{i}",
            origin_input_text="",
            origin_input_ids=array("q", ids),
            sampling_params=params,
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(req.origin_input_ids)
        reqs.append(req)
    return reqs


def prefill(
    runner: Any, reqs: Sequence[Any], max_tokens: int
) -> tuple[Any, Any, int]:
    """Prefill every request; returns the first sampled token of each request (a [B] device
    tensor), the batch that decodes them all, and the number of prefill forwards.
    """
    import torch
    from sglang.benchmark.one_batch import extend

    groups = prefill_groups(
        len(reqs), len(reqs[0].origin_input_ids), max_tokens
    )
    batch, first_tokens = None, []
    for group in groups:
        next_ids, _, group_batch = extend([reqs[i] for i in group], runner)
        first_tokens.append(next_ids)
        if batch is None:
            batch = group_batch
        else:
            batch.merge_batch(
                group_batch
            )  # what the scheduler does when prefilled requests join decoding
    return torch.cat(first_tokens), batch, len(groups)


def decode_step(runner: Any, batch: Any, tokens: Any) -> tuple[Any, bool]:
    """One engine step: a forward pass over the B last tokens, then sampling. Returns the sampled
    tokens (a [B] device tensor) and whether the forward replayed a CUDA graph.
    """
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    with torch.no_grad():
        batch.input_ids = tokens.to(torch.int64)
        batch.prepare_for_decode()
        forward_batch = ForwardBatch.init_new(
            batch, runner, return_hidden_states_before_norm=False
        )
        out = runner.forward(forward_batch)
        return runner.sample(out.logits_output, forward_batch), bool(
            out.can_run_graph
        )


def clear(runner: Any) -> None:
    """Free every request slot and KV-cache token before the next point."""
    runner.req_to_token_pool.clear()
    runner.token_to_kv_pool_allocator.clear()
