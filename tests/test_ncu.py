"""Matching Nsight Compute's kernel names to the torch profiler's."""

from pathlib import Path

import pytest

from roofscope.core import costmodel as cm
from roofscope.core import (
    trace,
)
from roofscope.measure import ncu
from roofscope.measure.ncu import comparable_name


def test_names_from_both_tools_agree():
    profiler = "void cutlass::device_kernel<vllm::cutlass_3x_gemm_sm90_fp8<cutlass::float_e4m3_t, vllm::c3x::ScaledEpilogue, cute::tuple<cute::C<64> > > >(T1)"
    ncu = "void cutlass::device_kernel<vllm::cutlass_3x_gemm_sm90_fp8<cutlass::float_e4m3_t, c3x::ScaledEpilogue, cute::tuple<cute::C<64>>>>"
    assert comparable_name(profiler)[:80] == comparable_name(ncu)[:80]
    assert comparable_name(
        "void at::native::vectorized_elementwise_kernel<4>"
    ) == comparable_name("void native::vectorized_elementwise_kernel<4>")


def test_parse_splits_windows_at_the_spin_kernel_and_converts_units(tmp_path):
    import pytest

    from roofscope.measure.ncu import parse

    header = '"ID","Kernel Name","Grid Size","Block Size","gpu__time_duration.sum","dram__bytes_read.sum","dram__bytes_write.sum"'
    units = '"","","","","usecond","Mbyte","Kbyte"'
    rows = [
        '"0","spin_kernel","(1, 1, 1)","(1, 1, 1)","1,000","0","0"',
        '"1","gemm","(132, 1, 1)","(128, 1, 1)","10","2.5","4"',
        '"2","spin_kernel","(1, 1, 1)","(1, 1, 1)","1,000","0","0"',
        '"3","attn","(64, 1, 1)","(256, 1, 1)","5","1","0"',
    ]
    path = tmp_path / "ncu.csv"
    path.write_text(
        "==PROF== noise\n" + "\n".join([header, units, *rows]) + "\n"
    )
    windows = parse(path)
    assert [[k.name for k in w] for w in windows] == [["gemm"], ["attn"]]
    gemm = windows[0][0]
    assert gemm.grid == (132, 1, 1) and gemm.t == pytest.approx(10e-6)
    assert gemm.read == pytest.approx(2.5e6) and gemm.write == pytest.approx(
        4e3
    )


def test_ncu_parse_header_only_and_skip_instr(tmp_path: Path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text('"ID","Kernel Name"\n')
    assert ncu.parse(empty_csv) == []

    k_eager = trace.Kernel(
        name="gemm",
        ts=0.0,
        dur=10.0,
        cat="kernel",
        label="mlp_up",
        layer=0,
        inv=0,
        step=0,
        grid=(1, 1, 1),
        block=(128, 1, 1),
        instr=False,
    )
    k1 = ncu.NcuKernel("gemm", (1, 1, 1), (128, 1, 1), 1e-5, 100.0, 50.0)
    k2 = ncu.NcuKernel("_rs_hist", (1, 1, 1), (128, 1, 1), 1e-5, 999.0, 999.0)
    by_comp = ncu.component_bytes([[k1, k2]], [k_eager], cm.gemma4_26b())[0]
    assert "instr" not in by_comp
    assert by_comp["dense"] == pytest.approx(150.0)
