"""Registry duy nhất để pipeline switch chunker bằng tên cấu hình."""

from __future__ import annotations

from typing import Any

from .base import BaseChunker
from .fixed import FixedTokenChunker
from .recursive import RecursiveTokenChunker
from .sahc import SAHCChunker
from .semantic import SemanticChunker


CHUNKER_REGISTRY: dict[str, type[BaseChunker]] = {
    "fixed": FixedTokenChunker,
    "recursive": RecursiveTokenChunker,
    "semantic": SemanticChunker,
    "sahc": SAHCChunker,
}


def create_chunker(method: str, **kwargs: Any) -> BaseChunker:
    """Khởi tạo chunker; unknown method phải fail rõ ràng."""

    normalized = method.strip().lower()
    try:
        chunker_class = CHUNKER_REGISTRY[normalized]
    except KeyError as error:
        supported = ", ".join(sorted(CHUNKER_REGISTRY))
        raise ValueError(
            f"Unsupported chunker={method!r}. Supported: {supported}"
        ) from error
    return chunker_class(**kwargs)
