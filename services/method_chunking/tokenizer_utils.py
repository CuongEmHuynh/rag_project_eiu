"""Adapter nhỏ để các chunker dùng chung một tokenizer do caller cung cấp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence


class TokenizerLike(Protocol):
    """Phần API tokenizer tối thiểu cần cho chunking theo token."""

    def encode(self, text: str, *, add_special_tokens: bool = False) -> Any: ...

    def decode(self, token_ids: Sequence[int], **kwargs: Any) -> str: ...


@dataclass(frozen=True, slots=True)
class TokenWindow:
    """Một cửa sổ token sau khi decode lại thành text."""

    text: str
    token_start: int
    token_end: int

    @property
    def token_length(self) -> int:
        return self.token_end - self.token_start


def encode_ids(tokenizer: TokenizerLike, text: str) -> list[int]:
    """Encode text và chuẩn hoá một số kiểu output tokenizer thông dụng."""

    encoded = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(encoded, "ids"):
        encoded = encoded.ids
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, dict):
        encoded = encoded.get("input_ids", [])
    if encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(token_id) for token_id in encoded]


def decode_ids(tokenizer: TokenizerLike, token_ids: Sequence[int]) -> str:
    """Decode token IDs mà không yêu cầu mọi tokenizer có cùng kwargs."""

    ids = list(token_ids)
    try:
        return str(
            tokenizer.decode(
                ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )
    except TypeError:
        try:
            return str(tokenizer.decode(ids, skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(ids))


def token_length(tokenizer: TokenizerLike, text: str) -> int:
    """Đếm token thật bằng tokenizer, không dùng số ký tự làm đại diện."""

    return len(encode_ids(tokenizer, text))


def iter_token_windows(
    tokenizer: TokenizerLike,
    text: str,
    *,
    max_tokens: int,
    overlap: int = 0,
) -> list[TokenWindow]:
    """Tạo các cửa sổ token không truncate âm thầm và không làm mất token."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")

    token_ids = encode_ids(tokenizer, text)
    if not token_ids:
        return []
    if len(token_ids) <= max_tokens:
        # Không encode/decode lại khi chưa cần split. Một số tokenizer (đặc biệt
        # PhoBERT BPE) không round-trip text tuyệt đối, làm sai char offset dù
        # nội dung vẫn tương đương về token.
        return [TokenWindow(text=text, token_start=0, token_end=len(token_ids))]

    windows: list[TokenWindow] = []
    start = 0
    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        decoded = decode_ids(tokenizer, token_ids[start:end])

        # Decode -> encode không luôn bảo toàn số token với tokenizer BPE. Co
        # source boundary cho đến khi chính text output cũng nằm trong budget.
        while end > start and token_length(tokenizer, decoded) > max_tokens:
            end -= 1
            decoded = decode_ids(tokenizer, token_ids[start:end])
        if end <= start:
            raise ValueError("tokenizer cannot produce a decodable window within max_tokens")

        windows.append(
            TokenWindow(
                text=decoded,
                token_start=start,
                token_end=end,
            )
        )
        if end == len(token_ids):
            break
        next_start = end - overlap
        start = next_start if next_start > start else end
    return windows


def token_offsets(tokenizer: TokenizerLike, text: str) -> list[tuple[int, int]] | None:
    """Lấy offset ký tự nếu tokenizer hỗ trợ; nếu không thì trả ``None``.

    Offset chỉ được dùng để audit ``start_char/end_char``.  Token boundary vẫn là
    nguồn sự thật ngay cả khi tokenizer không cung cấp offset mapping.
    """

    if not callable(tokenizer) or getattr(tokenizer, "is_fast", None) is False:
        return None
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
    except (TypeError, ValueError, NotImplementedError):
        return None

    offsets = encoded.get("offset_mapping") if isinstance(encoded, dict) else None
    if offsets is None:
        return None
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if offsets and isinstance(offsets[0], list) and offsets[0] and isinstance(offsets[0][0], list):
        offsets = offsets[0]
    return [(int(start), int(end)) for start, end in offsets]
