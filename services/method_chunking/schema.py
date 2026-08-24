"""Schema dùng chung cho các phương pháp chunking thực nghiệm.

Module này cố ý không phụ thuộc embedding model hay vector database.  Nhờ đó cùng
một tập :class:`Chunk` có thể được tái sử dụng cho nhiều thí nghiệm embedding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


@dataclass(slots=True)
class Document:
    """Một tài liệu đầu vào đã được OCR và chuẩn hoá."""

    document_id: str
    text: str
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển document thành dictionary có thể ghi JSON."""

        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Document":
        """Khôi phục document từ dictionary mà không dùng schema riêng."""

        return cls(
            document_id=str(data["document_id"]),
            text=str(data.get("text", "")),
            source_path=data.get("source_path"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class Chunk:
    """Output thống nhất của mọi chunker trong benchmark."""

    chunk_id: str
    document_id: str
    text: str
    chunk_method: str

    start_char: int = -1
    end_char: int = -1

    page_start: int | None = None
    page_end: int | None = None

    parent_id: str | None = None
    level: int | None = None

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển chunk thành dictionary có thể ghi JSONL."""

        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Chunk":
        """Khôi phục chunk và giữ nguyên metadata đặc thù của từng phương pháp."""

        return cls(
            chunk_id=str(data["chunk_id"]),
            document_id=str(data["document_id"]),
            text=str(data.get("text", "")),
            chunk_method=str(data["chunk_method"]),
            start_char=int(data.get("start_char", -1)),
            end_char=int(data.get("end_char", -1)),
            page_start=data.get("page_start"),
            page_end=data.get("page_end"),
            parent_id=data.get("parent_id"),
            level=data.get("level"),
            metadata=dict(data.get("metadata") or {}),
        )
