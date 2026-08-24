"""Recursive splitting với mọi giới hạn và overlap đều đo bằng token."""

from __future__ import annotations

from dataclasses import dataclass

from .base import BaseChunker
from .schema import Chunk, Document
from .tokenizer_utils import (
    TokenizerLike,
    iter_token_windows,
    token_length,
)


@dataclass(frozen=True, slots=True)
class _TextPiece:
    text: str
    start_char: int
    end_char: int


class RecursiveTokenChunker(BaseChunker):
    """Ưu tiên boundary lớn rồi đệ quy đến boundary nhỏ hơn khi cần."""

    name = "recursive"
    DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", "; ", ", ", " ", "")

    def __init__(
        self,
        tokenizer: TokenizerLike,
        chunk_size: int = 512,
        overlap: int = 64,
        separators: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if overlap < 0:
            raise ValueError("overlap must not be negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        chosen = tuple(separators) if separators is not None else self.DEFAULT_SEPARATORS
        if not chosen:
            raise ValueError("separators must not be empty")
        if "" not in chosen:
            chosen = (*chosen, "")

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = chosen

    def _length(self, text: str) -> int:
        return token_length(self.tokenizer, text)

    @staticmethod
    def _split_keep_separator(piece: _TextPiece, separator: str) -> list[_TextPiece]:
        """Tách literal separator và gắn separator vào piece đứng trước."""

        result: list[_TextPiece] = []
        local_start = 0
        while True:
            found = piece.text.find(separator, local_start)
            if found < 0:
                break
            local_end = found + len(separator)
            if local_end > local_start:
                result.append(
                    _TextPiece(
                        piece.text[local_start:local_end],
                        piece.start_char + local_start if piece.start_char >= 0 else -1,
                        piece.start_char + local_end if piece.start_char >= 0 else -1,
                    )
                )
            local_start = local_end
        if local_start < len(piece.text):
            result.append(
                _TextPiece(
                    piece.text[local_start:],
                    piece.start_char + local_start if piece.start_char >= 0 else -1,
                    piece.end_char,
                )
            )
        return result or [piece]

    def _token_fallback(self, piece: _TextPiece) -> list[_TextPiece]:
        """Boundary cuối cùng: token windows không overlap để không mất nội dung."""

        return [
            _TextPiece(window.text, -1, -1)
            for window in iter_token_windows(
                self.tokenizer,
                piece.text,
                max_tokens=self.chunk_size,
                overlap=0,
            )
        ]

    def _make_atoms(self, piece: _TextPiece, separator_index: int = 0) -> list[_TextPiece]:
        """Đệ quy cho đến khi mỗi atom không vượt token budget."""

        if self._length(piece.text) <= self.chunk_size:
            return [piece]
        if separator_index >= len(self.separators):
            return self._token_fallback(piece)

        selected_index = separator_index
        while selected_index < len(self.separators):
            separator = self.separators[selected_index]
            if separator == "" or separator in piece.text:
                break
            selected_index += 1

        if selected_index >= len(self.separators) or self.separators[selected_index] == "":
            return self._token_fallback(piece)

        parts = self._split_keep_separator(piece, self.separators[selected_index])
        if len(parts) == 1:
            return self._make_atoms(piece, selected_index + 1)

        atoms: list[_TextPiece] = []
        for part in parts:
            if self._length(part.text) <= self.chunk_size:
                atoms.append(part)
            else:
                atoms.extend(self._make_atoms(part, selected_index + 1))
        return atoms

    def _merge_atoms(self, atoms: list[_TextPiece]) -> list[_TextPiece]:
        """Pack atom theo chunk_size và giữ overlap gần nhất có thể theo atom."""

        merged: list[_TextPiece] = []
        current: list[_TextPiece] = []

        def joined(items: list[_TextPiece]) -> str:
            return "".join(item.text for item in items)

        def emit() -> None:
            if not current:
                return
            text = joined(current)
            if not text.strip():
                return
            valid_offsets = all(item.start_char >= 0 and item.end_char >= 0 for item in current)
            merged.append(
                _TextPiece(
                    text=text,
                    start_char=current[0].start_char if valid_offsets else -1,
                    end_char=current[-1].end_char if valid_offsets else -1,
                )
            )

        for atom in atoms:
            candidate = joined([*current, atom])
            if current and self._length(candidate) > self.chunk_size:
                emit()

                while current and self._length(joined(current)) > self.overlap:
                    current.pop(0)
                while current and self._length(joined([*current, atom])) > self.chunk_size:
                    current.pop(0)

            current.append(atom)

        emit()
        return merged

    def split(self, document: Document) -> list[Chunk]:
        """Tách document bằng hierarchy separator rồi pack với token overlap."""

        if not document.text or not document.text.strip():
            return []

        root = _TextPiece(document.text, 0, len(document.text))
        atoms = self._make_atoms(root)
        pieces = self._merge_atoms(atoms)
        chunks: list[Chunk] = []

        for index, piece in enumerate(pieces):
            length = self._length(piece.text)
            if length > self.chunk_size:
                raise RuntimeError("recursive chunk exceeded chunk_size after fallback")
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}__recursive__{index:06d}",
                    document_id=document.document_id,
                    text=piece.text,
                    chunk_method=self.name,
                    start_char=piece.start_char,
                    end_char=piece.end_char,
                    metadata={
                        "token_length": length,
                        "chunk_size": self.chunk_size,
                        "overlap": self.overlap,
                        "separators": list(self.separators),
                    },
                )
            )
        return chunks
