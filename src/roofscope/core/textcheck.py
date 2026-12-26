"""Do the measured steps decode text, or repetition loops?

Routing, and hence the expert bytes of a pass, depends on the text being generated. An
instruction-tuned checkpoint that receives raw token ids without its chat template tends to repeat a
few tokens, and its expert counts then describe loops, not text. Every analysed point therefore
reports the share of its measured chunks that look like text: a chunk of `chunk` generated tokens
is text-like when it holds at least `min_distinct` distinct tokens (40 of 256 for a
TD canvas, 20 of 48 for AR).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

#: decoder -> (tokens per chunk, distinct tokens for a text-like chunk)
THRESHOLDS = {"td": (256, 40), "ar": (48, 20)}


def text_like_chunks(
    tokens: npt.NDArray[np.integer], chunks: int, chunk: int, min_distinct: int
) -> list[bool]:
    """For each full chunk among the last `chunks` chunks: >= `min_distinct` distinct tokens."""
    n_full = min(chunks, len(tokens) // chunk)
    if n_full == 0:
        return []
    measured = tokens[len(tokens) - n_full * chunk :]
    return [
        len(set(measured[i : i + chunk].tolist())) >= min_distinct
        for i in range(0, len(measured), chunk)
    ]


def text_like_share(
    requests: Iterable[npt.NDArray[np.integer]], mode: str, measured_tokens: int
) -> float | None:
    """Share of text-like chunks over the last `measured_tokens` generated tokens of every request
    (the measurement windows), or None when no request generated that many.
    """
    chunk, min_distinct = THRESHOLDS[mode]
    chunks = max(1, measured_tokens // chunk)
    flags = [
        f
        for tokens in requests
        if len(tokens) >= chunk
        for f in text_like_chunks(tokens, chunks, chunk, min_distinct)
    ]
    return float(np.mean(flags)) if flags else None
