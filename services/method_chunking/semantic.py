"""Semantic chunking: atomic units -> embeddings -> distance -> boundaries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from .base import BaseChunker
from .schema import Chunk, Document
from .tokenizer_utils import (
    TokenizerLike,
    iter_token_windows,
    token_length,
)


class SemanticModelLike(Protocol):
    """Model boundary detection chỉ cần cung cấp ``encode(list[str])``."""

    def encode(self, texts: Sequence[str], **kwargs: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class AtomicUnit:
    """Đơn vị câu/dòng nhỏ nhất kèm offset để debug boundary."""

    text: str
    start_char: int
    end_char: int


@dataclass(slots=True)
class _Group:
    start_unit: int
    end_unit: int


_ATOMIC_BOUNDARY = re.compile(r"(?<=[.!?…;:])(?:[ \t]+|\n+)|\n+")


def split_atomic_units(text: str) -> list[AtomicUnit]:
    """Tách câu/dòng OCR và giữ offset của phần text không phải whitespace."""

    units: list[AtomicUnit] = []
    start = 0
    for match in _ATOMIC_BOUNDARY.finditer(text):
        _append_atomic_unit(units, text, start, match.start())
        start = match.end()
    _append_atomic_unit(units, text, start, len(text))
    return units


def _append_atomic_unit(
    units: list[AtomicUnit],
    source: str,
    start: int,
    end: int,
) -> None:
    raw = source[start:end]
    if not raw.strip():
        return
    left_trim = len(raw) - len(raw.lstrip())
    right_end = len(raw.rstrip())
    actual_start = start + left_trim
    actual_end = start + right_end
    units.append(AtomicUnit(source[actual_start:actual_end], actual_start, actual_end))


class SemanticChunker(BaseChunker):
    """Tạo boundary tại các cặp atomic unit có cosine distance lớn."""

    name = "semantic"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        semantic_model: SemanticModelLike,
        *,
        breakpoint_mode: str = "percentile",
        breakpoint_percentile: float = 90.0,
        breakpoint_threshold: float | None = None,
        stddev_multiplier: float = 1.0,
        buffer_size: int = 1,
        min_tokens: int = 256,
        target_tokens: int = 512,
        max_tokens: int = 1024,
        fallback_overlap: int = 0,
        semantic_model_name: str | None = None,
    ) -> None:
        if not 0 <= breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be in [0, 100]")
        if buffer_size < 0:
            raise ValueError("buffer_size must not be negative")
        if min_tokens < 0 or not (min_tokens <= target_tokens <= max_tokens):
            raise ValueError("require 0 <= min_tokens <= target_tokens <= max_tokens")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        if fallback_overlap < 0 or fallback_overlap >= max_tokens:
            raise ValueError("fallback_overlap must be in [0, max_tokens)")
        if breakpoint_mode not in {"percentile", "absolute", "stddev"}:
            raise ValueError("breakpoint_mode must be percentile, absolute, or stddev")
        if breakpoint_mode == "absolute" and breakpoint_threshold is None:
            raise ValueError("breakpoint_threshold is required for absolute mode")

        self.tokenizer = tokenizer
        self.semantic_model = semantic_model
        self.breakpoint_mode = breakpoint_mode
        self.breakpoint_percentile = breakpoint_percentile
        self.breakpoint_threshold = breakpoint_threshold
        self.stddev_multiplier = stddev_multiplier
        self.buffer_size = buffer_size
        self.min_tokens = min_tokens
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.fallback_overlap = fallback_overlap
        self.semantic_model_name = semantic_model_name or str(
            getattr(semantic_model, "model_name", semantic_model.__class__.__name__)
        )

    def _length(self, text: str) -> int:
        return token_length(self.tokenizer, text)

    def _context_windows(self, units: list[AtomicUnit]) -> list[str]:
        windows: list[str] = []
        for index in range(len(units)):
            start = max(0, index - self.buffer_size)
            end = min(len(units), index + self.buffer_size + 1)
            windows.append(" ".join(unit.text for unit in units[start:end]))
        return windows

    def _encode(self, texts: list[str]) -> np.ndarray:
        try:
            encoded = self.semantic_model.encode(texts, normalize_embeddings=True)
        except TypeError:
            encoded = self.semantic_model.encode(texts)
        embeddings = np.asarray(encoded, dtype=np.float64)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
            raise ValueError("semantic_model.encode returned an invalid embedding shape")
        if not np.isfinite(embeddings).all():
            raise ValueError("semantic_model.encode returned NaN or Inf")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(norms, np.finfo(np.float64).eps)

    @staticmethod
    def _distances(embeddings: np.ndarray) -> np.ndarray:
        if len(embeddings) < 2:
            return np.asarray([], dtype=np.float64)
        similarities = np.sum(embeddings[:-1] * embeddings[1:], axis=1)
        return 1.0 - np.clip(similarities, -1.0, 1.0)

    def _threshold(self, distances: np.ndarray) -> float:
        if distances.size == 0:
            return float("inf")
        if self.breakpoint_mode == "percentile":
            return float(np.percentile(distances, self.breakpoint_percentile))
        if self.breakpoint_mode == "absolute":
            return float(self.breakpoint_threshold)
        return float(np.mean(distances) + self.stddev_multiplier * np.std(distances))

    @staticmethod
    def _initial_groups(distances: np.ndarray, threshold: float) -> list[_Group]:
        boundaries = [index for index, value in enumerate(distances) if value > threshold]
        groups: list[_Group] = []
        start = 0
        for boundary in boundaries:
            groups.append(_Group(start, boundary))
            start = boundary + 1
        groups.append(_Group(start, len(distances)))
        return groups

    @staticmethod
    def _group_text(document: Document, units: list[AtomicUnit], group: _Group) -> str:
        start = units[group.start_unit].start_char
        end = units[group.end_unit].end_char
        return document.text[start:end]

    def _merge_short_groups(
        self,
        document: Document,
        units: list[AtomicUnit],
        groups: list[_Group],
        distances: np.ndarray,
    ) -> list[_Group]:
        """Merge chunk ngắn với neighbor gần semantic nhất nếu không vượt max."""

        if self.min_tokens == 0:
            return groups
        while len(groups) > 1:
            changed = False
            for index, group in enumerate(groups):
                if self._length(self._group_text(document, units, group)) >= self.min_tokens:
                    continue

                candidates: list[tuple[bool, float, int]] = []
                if index > 0:
                    merged = _Group(groups[index - 1].start_unit, group.end_unit)
                    size = self._length(self._group_text(document, units, merged))
                    if size <= self.max_tokens:
                        distance = float(distances[group.start_unit - 1])
                        candidates.append((size > self.target_tokens, distance, index - 1))
                if index + 1 < len(groups):
                    merged = _Group(group.start_unit, groups[index + 1].end_unit)
                    size = self._length(self._group_text(document, units, merged))
                    if size <= self.max_tokens:
                        distance = float(distances[group.end_unit])
                        candidates.append((size > self.target_tokens, distance, index + 1))

                if not candidates:
                    continue
                _, _, neighbor = min(candidates)
                left = min(index, neighbor)
                right = max(index, neighbor)
                groups[left] = _Group(groups[left].start_unit, groups[right].end_unit)
                groups.pop(right)
                changed = True
                break
            if not changed:
                break
        return groups

    def split(self, document: Document) -> list[Chunk]:
        """Chạy đầy đủ semantic boundary pipeline và áp dụng min/max guard."""

        units = split_atomic_units(document.text)
        if not units:
            return []

        embeddings = self._encode(self._context_windows(units))
        distances = self._distances(embeddings)
        threshold = self._threshold(distances)
        groups = self._initial_groups(distances, threshold)
        groups = self._merge_short_groups(document, units, groups, distances)

        chunks: list[Chunk] = []
        for group_index, group in enumerate(groups):
            text = self._group_text(document, units, group)
            group_start = units[group.start_unit].start_char
            group_end = units[group.end_unit].end_char
            windows = iter_token_windows(
                self.tokenizer,
                text,
                max_tokens=self.max_tokens,
                overlap=self.fallback_overlap,
            )
            fallback_used = len(windows) > 1

            for part_index, window in enumerate(windows):
                chunk_index = len(chunks)
                before = (
                    float(distances[group.start_unit - 1])
                    if group.start_unit > 0
                    else None
                )
                after = (
                    float(distances[group.end_unit])
                    if group.end_unit < len(units) - 1
                    else None
                )
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.document_id}__semantic__{chunk_index:06d}",
                        document_id=document.document_id,
                        text=window.text,
                        chunk_method=self.name,
                        start_char=group_start if not fallback_used else -1,
                        end_char=group_end if not fallback_used else -1,
                        metadata={
                            "token_length": window.token_length,
                            "semantic_model": self.semantic_model_name,
                            "breakpoint_mode": self.breakpoint_mode,
                            "breakpoint_threshold": threshold,
                            "breakpoint_distance_before": before,
                            "breakpoint_distance_after": after,
                            "buffer_size": self.buffer_size,
                            "min_tokens": self.min_tokens,
                            "target_tokens": self.target_tokens,
                            "max_tokens": self.max_tokens,
                            "atomic_unit_start": group.start_unit,
                            "atomic_unit_end": group.end_unit,
                            "group_index": group_index,
                            "fallback_split": fallback_used,
                            "fallback_part": part_index if fallback_used else None,
                            "fallback_token_start": window.token_start if fallback_used else None,
                            "fallback_token_end": window.token_end if fallback_used else None,
                        },
                    )
                )
        return chunks
