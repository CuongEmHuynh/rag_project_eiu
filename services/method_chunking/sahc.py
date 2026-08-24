"""Adapter đưa output SAHC/structure-aware parser về Common Chunk schema."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .base import BaseChunker
from .schema import Chunk, Document
from .tokenizer_utils import TokenizerLike, iter_token_windows, token_length


_TEXT_FIELDS = ("text", "normalized_text", "text_normalized", "content", "retrieval_text")


def _value(node: Any, name: str, default: Any = None) -> Any:
    if isinstance(node, Mapping):
        return node.get(name, default)
    return getattr(node, name, default)


def _node_text(node: Any) -> str:
    for field in _TEXT_FIELDS:
        value = _value(node, field)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _top_level_nodes(parsed: Any) -> list[Any]:
    if parsed is None:
        return []
    if isinstance(parsed, Mapping) and "nodes" in parsed:
        parsed = parsed["nodes"]
    if isinstance(parsed, Mapping):
        if any(field in parsed for field in _TEXT_FIELDS):
            return [parsed]
        return list(parsed.values())
    if isinstance(parsed, Iterable) and not isinstance(parsed, (str, bytes)):
        return list(parsed)
    return [parsed]


def _walk_nodes(nodes: list[Any]) -> list[tuple[Any, int, str | None]]:
    """Flatten object tree nhưng không nhân đôi node được parser trả nhiều lần."""

    flattened: list[tuple[Any, int, str | None]] = []
    seen_objects: set[int] = set()

    def visit(node: Any, depth: int, structural_parent: str | None) -> None:
        if isinstance(node, (str, bytes)):
            return
        marker = id(node)
        if marker in seen_objects:
            return
        seen_objects.add(marker)

        node_id = _value(node, "node_id", _value(node, "id"))
        flattened.append((node, depth, structural_parent))
        children = _value(node, "children", None)
        if children is None:
            children = _value(node, "child_nodes", None)
        if isinstance(children, Mapping):
            children = children.values()
        if isinstance(children, Iterable) and not isinstance(children, (str, bytes)):
            for child in children:
                visit(child, depth + 1, str(node_id) if node_id is not None else structural_parent)

    for top_level in nodes:
        visit(top_level, 0, None)
    return flattened


class SAHCChunker(BaseChunker):
    """Bọc một parser SAHC có ``parse`` hoặc một callable tương đương.

    ``parser_input`` mặc định là ``"text"`` đúng contract trong đặc tả.  Chọn
    ``"document"`` nếu parser của dự án cần cả metadata/schema Document.
    """

    name = "sahc"

    def __init__(
        self,
        sahc_parser: Any,
        tokenizer: TokenizerLike,
        *,
        min_tokens: int = 0,
        target_tokens: int | None = None,
        max_tokens: int = 2048,
        fallback_overlap: int = 0,
        parser_input: str = "text",
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        if min_tokens < 0 or min_tokens > max_tokens:
            raise ValueError("min_tokens must be in [0, max_tokens]")
        if target_tokens is not None and not (min_tokens <= target_tokens <= max_tokens):
            raise ValueError("target_tokens must be between min_tokens and max_tokens")
        if fallback_overlap < 0 or fallback_overlap >= max_tokens:
            raise ValueError("fallback_overlap must be in [0, max_tokens)")
        if parser_input not in {"text", "document"}:
            raise ValueError("parser_input must be 'text' or 'document'")

        self.sahc_parser = sahc_parser
        self.tokenizer = tokenizer
        self.min_tokens = min_tokens
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.fallback_overlap = fallback_overlap
        self.parser_input = parser_input

    def _parse(self, document: Document) -> Any:
        parser = getattr(self.sahc_parser, "parse", None)
        if not callable(parser):
            parser = self.sahc_parser
        if not callable(parser):
            raise TypeError("sahc_parser must be callable or expose parse()")
        payload = document.text if self.parser_input == "text" else document
        return parser(payload)

    def split(self, document: Document) -> list[Chunk]:
        """Map node SAHC và safe-split node quá dài mà vẫn giữ hierarchy metadata."""

        parsed = self._parse(document)
        nodes = _walk_nodes(_top_level_nodes(parsed))
        chunks: list[Chunk] = []

        for node_index, (node, depth, structural_parent) in enumerate(nodes):
            text = _node_text(node)
            if not text.strip():
                continue

            source_node_id = _value(node, "node_id", _value(node, "id", f"node-{node_index}"))
            parent_id = _value(node, "parent_id", structural_parent)
            level = _value(node, "level", depth)
            section_path = _value(node, "section_path", None)
            if isinstance(section_path, str):
                section_path = [section_path]
            elif section_path is not None:
                section_path = list(section_path)

            node_metadata = dict(_value(node, "metadata", {}) or {})
            node_token_length = token_length(self.tokenizer, text)
            windows = iter_token_windows(
                self.tokenizer,
                text,
                max_tokens=self.max_tokens,
                overlap=self.fallback_overlap,
            )
            fallback_used = len(windows) > 1

            for part_index, window in enumerate(windows):
                chunk_index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.document_id}__sahc__{chunk_index:06d}",
                        document_id=document.document_id,
                        text=window.text,
                        chunk_method=self.name,
                        start_char=int(_value(node, "start_char", -1)) if not fallback_used else -1,
                        end_char=int(_value(node, "end_char", -1)) if not fallback_used else -1,
                        page_start=_value(node, "page_start", None),
                        page_end=_value(node, "page_end", None),
                        parent_id=str(parent_id) if parent_id is not None else None,
                        level=int(level) if level is not None else None,
                        metadata={
                            **node_metadata,
                            "token_length": window.token_length,
                            "source_node_token_length": node_token_length,
                            "source_node_id": str(source_node_id),
                            "section_path": section_path,
                            "source_block_ids": list(_value(node, "source_block_ids", []) or []),
                            "min_tokens": self.min_tokens,
                            "target_tokens": self.target_tokens,
                            "max_tokens": self.max_tokens,
                            "fallback_split": fallback_used,
                            "fallback_part": part_index if fallback_used else None,
                            "fallback_token_start": window.token_start if fallback_used else None,
                            "fallback_token_end": window.token_end if fallback_used else None,
                        },
                    )
                )
        return chunks
