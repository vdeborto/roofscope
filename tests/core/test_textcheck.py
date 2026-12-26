"""Text or loops: the share of text-like chunks."""

import numpy as np
import pytest

from roofscope.core import (
    textcheck,
)
from roofscope.core.textcheck import text_like_chunks, text_like_share


def test_loops_are_not_text():
    loop = np.array([1, 2, 3] * 200)
    text = np.arange(600)
    assert text_like_chunks(loop, 2, 256, 40) == [False, False]
    assert text_like_chunks(text, 2, 256, 40) == [True, True]
    assert text_like_share([loop, text], "td", 512) == 0.5
    assert text_like_share([np.arange(10)], "td", 512) is None


def test_textcheck_ignores_trailing_short_chunk():
    # Two full 64-token varied chunks plus a 5-token repeated tail (total 133 tokens).
    req = np.array(list(range(128)) + [0] * 5, dtype=np.int32)
    share = textcheck.text_like_share([req], mode="ar", measured_tokens=133)
    assert share == pytest.approx(1.0)
