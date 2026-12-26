"""The device check of every GPU entry point."""


def test_gpu_names_match_as_whole_words():
    from roofscope.engine.gpu import matches

    assert matches("h100", "NVIDIA H100 80GB HBM3") and matches(
        "h200", "NVIDIA H200"
    )
    assert matches("b200", "NVIDIA B200") and matches(
        "a100", "NVIDIA A100-SXM4-80GB"
    )
    assert not matches("h100", "NVIDIA H200") and not matches(
        "h200", "NVIDIA GH200 480GB"
    )
