"""Fixed-size token chunking baseline."""

from __future__ import annotations

from .base import BaseChunker
from .schema import Chunk, Document
from .tokenizer_utils import TokenizerLike, iter_token_windows, token_offsets


class FixedTokenChunker(BaseChunker):
    """Cắt cửa sổ token có kích thước cố định và overlap cấu hình được."""

    name = "fixed"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        chunk_size: int = 512,
        overlap: int = 64,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if overlap < 0:
            raise ValueError("overlap must not be negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, document: Document) -> list[Chunk]:
        """Tách document theo token; input rỗng sinh danh sách rỗng."""

        windows = iter_token_windows(
            self.tokenizer,
            document.text,
            max_tokens=self.chunk_size,
            overlap=self.overlap,
        )
        offsets = token_offsets(self.tokenizer, document.text)
        chunks: list[Chunk] = []

        for index, window in enumerate(windows):
            start_char = -1
            end_char = -1
            if offsets and window.token_end <= len(offsets):
                start_char = offsets[window.token_start][0]
                end_char = offsets[window.token_end - 1][1]

            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}__fixed__{index:06d}",
                    document_id=document.document_id,
                    text=window.text,
                    chunk_method=self.name,
                    start_char=start_char,
                    end_char=end_char,
                    metadata={
                        "token_length": window.token_length,
                        "token_start": window.token_start,
                        "token_end": window.token_end,
                        "chunk_size": self.chunk_size,
                        "overlap": self.overlap,
                    },
                )
            )
        return chunks
