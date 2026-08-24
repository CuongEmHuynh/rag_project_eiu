"""Thống kê phân phối token của chunk artifact sau mỗi lần chunking."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .schema import Chunk
from .tokenizer_utils import TokenizerLike, token_length


def compute_chunk_stats(
    chunks: Sequence[Chunk],
    tokenizer: TokenizerLike,
) -> dict[str, int | float]:
    """Tính các metric bắt buộc trong đặc tả bằng cùng tokenizer benchmark."""

    lengths = [token_length(tokenizer, chunk.text) for chunk in chunks]
    if not lengths:
        return {"chunk_count": 0}

    values = np.asarray(lengths, dtype=np.float64)
    return {
        "chunk_count": len(lengths),
        "mean_tokens": float(np.mean(values)),
        "median_tokens": float(np.median(values)),
        "std_tokens": float(np.std(values)),
        "min_tokens": int(np.min(values)),
        "max_tokens": int(np.max(values)),
        "p50_tokens": float(np.percentile(values, 50)),
        "p75_tokens": float(np.percentile(values, 75)),
        "p90_tokens": float(np.percentile(values, 90)),
        "p95_tokens": float(np.percentile(values, 95)),
        "p99_tokens": float(np.percentile(values, 99)),
    }
