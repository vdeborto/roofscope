"""Carrying eager labels over to graph-mode kernels."""

from roofscope.core import costmodel as cm
from roofscope.core import (
    labels,
    trace,
)
from roofscope.core.labels import Labeler, refine_label
from roofscope.core.trace import Kernel

MODEL = cm.gemma4_26b("gemma-4-26B-A4B-it", self_cond=False)


def K(
    name: str,
    step: int,
    label: str = "step",
    dur: float = 10.0,
    grid: tuple[int, ...] = (1,),
    layer: int = -1,
) -> Kernel:
    return Kernel(
        name, 0.0, dur, "kernel", label, layer, 0, step, grid, (128,), False
    )


def test_same_count_matches_by_occurrence():
    # the FP8 GEMM serves the QKV and output projections: its first occurrence is qkv_proj
    eager = [
        K("gemm_fp8", 0, "qkv_proj", layer=0),
        K("gemm_fp8", 0, "o_proj", layer=0),
    ]
    lab = Labeler(eager, MODEL)
    assert lab.label_step([K("gemm_fp8", 5), K("gemm_fp8", 5)]) == [
        "qkv_proj",
        "o_proj",
    ]


def test_different_count_takes_the_majority_and_reports_it():
    eager = [
        K("gemm_a", 0, "qkv_proj", layer=0),
        K("gemm_a", 0, "o_proj", layer=0),
        K("ew", 0, "layer_other"),
    ]
    lab = Labeler(eager, MODEL)
    out = lab.label_step([K("gemm_a", 6), K("gemm_a", 6), K("gemm_a", 6)])
    assert len(out) == 3 and set(out) <= {
        "qkv_proj",
        "o_proj",
    }  # never a wrapped occurrence index
    assert lab.stats["ambiguous_us"] == 30.0


def test_router_rule_instrumentation_and_unmatched():
    lab = Labeler([K("moe_kernel", 0, "moe", layer=0)], MODEL)
    ks = [
        K("cublas_splitK_gemm", 1),
        K("splitKreduce_kernel", 1),
        K("moe_kernel", 1),
        K("_rs_routing_hist", 1),
    ]
    assert lab.label_step(ks) == ["router", "router", "moe", "instr"]
    assert lab.label_step([K("mystery", 2)]) == ["unmatched"]
    assert lab.stats["unmatched_us"] == 10.0


def test_compiler_fused_kernels_are_outside_the_model():
    lab = Labeler([K("gemm", 0, "qkv_proj")], MODEL)
    assert lab.label_step([K("triton_red_fused_add_rms_norm_0", 1)]) == [
        "fused_elementwise"
    ]


def test_refine_splits_attention_by_layer_kind():
    # Gemma 4: layer i (0-based) is global when i + 1 is a multiple of 6
    assert (
        refine_label(K("attn_fwd", 0, "attn", layer=0), MODEL) == "attn_window"
    )
    assert (
        refine_label(K("attn_fwd", 0, "attn", layer=5), MODEL) == "attn_global"
    )
    assert refine_label(K("nvjet_gemm", 0, "lm_head"), MODEL) == "lm_head"
    assert refine_label(K("softcap", 0, "lm_head"), MODEL) == "logits_other"
    assert refine_label(K("nvjet_gemm", 0, "sampler"), MODEL) == "sc_softemb"


def test_kernel_table_groups_by_component_label_and_name_per_step():
    from roofscope.core.accounting import kernel_table

    eager = [
        K("gemm_fp8", 0, "qkv_proj", layer=0),
        K("gemm_fp8", 0, "o_proj", layer=0),
    ]
    graph = [K("gemm_fp8", s, dur=d) for s in (3, 4) for d in (30.0, 10.0)]
    graph += [K("triton_red_fused_add_rms_norm_0", s, dur=5.0) for s in (3, 4)]
    rows = kernel_table(graph, eager, MODEL, steps=2)
    assert [
        (r.component, r.label, r.ms_per_step, r.calls_per_step) for r in rows
    ] == [
        ("dense", "qkv_proj", 0.03, 1.0),
        ("dense", "o_proj", 0.01, 1.0),
        ("outside", "fused_elementwise", 0.005, 1.0),
    ]


def test_split_kv_combine_takes_the_label_of_its_attention_kernel():
    lab = Labeler([K("flash_fwd", 0, "attn_global", layer=0)], MODEL)
    combine = (
        "void cutlass::device_kernel<flash::FlashAttnFwdCombine<cute::tuple<>>>"
    )
    assert lab.label_step(
        [K("flash_fwd", 1), K(combine, 1), K(combine, 1, label="x")]
    ) == ["attn_global", "attn_global", "attn_global"]
    assert lab.label_step([K(combine, 2)]) == [
        "unmatched"
    ]  # no attention before it


def test_a_kernel_family_with_another_tile_choice_takes_the_family_label():
    # graph mode can pick another template of the same kernel: FlashAttention's split-KV variant,
    # FlashInfer's autotuned MoE GEMM tiles; same block size, same first FAMILY_PREFIX characters
    flash = "void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<"
    bmm = "bmm_Bfloat16_MxE2m1Bfloat16_castBfloat16_patch_Fp32_Ab32_t128x16x256"
    eager = [
        K(flash + "false>", 0, "attn_window", grid=(132,), layer=0),
        K(bmm + "u2_s3_rgTma", 0, "moe", grid=(24, 32), layer=0),
    ]
    lab = Labeler(eager, MODEL)
    assert lab.label_step(
        [
            K(flash + "true>", 1, grid=(132,)),
            K(bmm + "_s3_rgTma_clmp", 1, grid=(24, 32)),
            K(flash + "true>", 1, grid=(99,)),
            K("bmm_other_family", 1, grid=(24, 32)),
        ]
    ) == [
        "attn_window",
        "moe",
        "attn_window",
        "unmatched",
    ]  # another tile, hence grid, of the same kernel


def test_a_kernel_with_another_name_in_the_same_place_takes_the_eager_label():
    # cuBLAS may choose another algorithm (another kernel name) in the graph run's process
    eager = [
        K("norm", 0, "layer_other"),
        K("nvjet_a", 0, "qkv_proj"),
        K("rope", 0, "layer_other"),
        K("attn_fwd", 0, "attn", layer=0),
        K("nvjet_b", 0, "o_proj"),
        K("add", 0, "layer_other"),
    ]
    lab = Labeler(eager, MODEL)
    # torch.compile fused norm and rope into one kernel; the GEMMs still correspond in order
    assert lab.label_step(
        [
            K("triton_red_fused_norm_rope", 1),
            K("nvjet_x", 1),
            K("attn_fwd", 1),
            K("nvjet_y", 1),
            K("add", 1),
        ]
    ) == [
        "fused_elementwise",
        "qkv_proj",
        "attn_window",
        "o_proj",
        "layer_other",
    ]
    # two GEMMs in the place of one: no correspondence, no label
    assert lab.label_step(
        [K("norm", 2), K("nvjet_x", 2), K("nvjet_z", 2), K("attn_fwd", 2)]
    )[1:3] == ["unmatched", "unmatched"]


def test_the_family_prefix_stops_before_a_tile_spec():
    eager = [
        K(
            "bmm_E4m3_E4m3E4m3_Fp32_t128x16x128_s6_more",
            0,
            "moe",
            grid=(10,),
            layer=0,
        )
    ]
    lab = Labeler(eager, MODEL)
    assert lab.label_step(
        [K("bmm_E4m3_E4m3E4m3_Fp32_t128x8x128u2_s8_more", 1, grid=(40,))]
    ) == ["moe"]


def test_labels_respects_instr_and_protects_elementwise():
    k_instr = trace.Kernel(
        name="_rs_hist_kernel",
        ts=0.0,
        dur=5.0,
        cat="kernel",
        label="mlp",
        layer=0,
        inv=0,
        step=0,
        grid=(1, 1, 1),
        block=(128, 1, 1),
        instr=True,
    )
    lab = labels.Labeler([], cm.gemma4_26b())
    out = lab.label_step([k_instr])
    assert out == ["instr"]
    assert "voidvectorized_elementwise_kernel" in labels.GENERIC_PREFIXES
