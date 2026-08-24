"""Interface tối thiểu mà mọi chunker phải tuân theo."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .schema import Chunk, Document


class BaseChunker(ABC):
    """Boundary strategy thuần: Document -> list[Chunk]."""

    name: str

    @abstractmethod
    def split(self, document: Document) -> list[Chunk]:
        """Tách một document; không embedding và không ghi vector database."""

        raise NotImplementedError
