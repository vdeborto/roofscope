"""Which cost-model description a run gets."""

from roofscope import models
from roofscope.core import (
    structure,
)


def test_models_resolve_matches_quantization_before_measured_bytes():
    """models.resolve must only apply bundled measured bytes when requested weights match."""
    # DeepSeek-V2-Lite-Chat bundled JSON was measured in fp8.
    s_fp8, _ = models.resolve(
        "deepseek-ai/DeepSeek-V2-Lite-Chat", "ar", weights="fp8"
    )
    s_bf16, _ = models.resolve(
        "deepseek-ai/DeepSeek-V2-Lite-Chat", "ar", weights="bf16"
    )
    assert isinstance(s_fp8, structure.Structure)
    assert isinstance(s_bf16, structure.Structure)
    assert s_fp8.layers[0].mixer.projections.bytes is not None
    assert s_bf16.layers[0].mixer.projections.bytes is None
