"""Prompt windows of exact token length."""

import numpy as np
import pytest

from roofscope.data import prompts


def test_prompts_windows_validation_and_raw_framing():
    stream = np.arange(200, dtype=np.int32)
    ws = prompts.windows(stream, B=3, C=16, offset=0)
    assert len(ws) == 3 and all(len(w) == 16 for w in ws)
    with pytest.raises(ValueError, match=">= 0"):
        prompts.windows(stream, B=-1, C=16)
    with pytest.raises(ValueError, match="> 0"):
        prompts.windows(stream, B=1, C=0)

    raw_frame = prompts.framer("raw", "unused")
    assert raw_frame([1, 2, 3]) == [1, 2, 3]
