"""Index kết quả của từng phương pháp chunking vào collection Qdrant riêng.

Chạy từ thư mục gốc của dự án::

    env/bin/python -m services.method_chunking.index_qdrant --run-id r001

Tên collection mặc định tuân theo đặc tả thực nghiệm::

    rag__fixed__bge_m3__512__r001
    rag__recursive__bge_m3__512__r001
    rag__semantic__bge_m3__dynamic__r001
    rag__sahc__bge_m3__dynamic__r001

Script không tự xoá collection đã tồn tại. Truyền ``--recreate`` khi thực sự
muốn xoá rồi tạo lại các collection của run đang chọn.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import unicodedata
import uuid

import numpy as np
from sentence_transformers import SentenceTransformer

from .main import (
    BGE_M3_MODEL,
    SERVERQDRANT,
    create_chunkers,
    load_documents,
    run_chunker,
)
from .schema import Chunk, Document
from .text_preparation import normalize_ocr_txt
from .tokenizer_utils import token_length


CHUNK_METHODS = ("fixed", "recursive", "semantic", "sahc")
METHOD_LENGTH_LABEL = {
    "fixed": "512",
    "recursive": "512",
    "semantic": "dynamic",
    "sahc": "dynamic",
}
DEFAULT_COLLECTION_PREFIX = "rag"
DEFAULT_RUN_ID = "r001"
DEFAULT_METADATA_CSV = Path("data/documents.csv")
PAYLOAD_SCHEMA_VERSION = "rag_payload_v1"
CHUNKER_VERSION = "1.0.0"
VIETNAM_TIMEZONE = timezone(timedelta(hours=7))


@dataclass(frozen=True, slots=True)
class IndexResult:
    """Kết quả index của một phương pháp chunking."""

    method: str
    experiment_id: str
    collection_name: str
    chunk_count: int
    vector_dimension: int
    dry_run: bool


def _text(value: Any) -> str:
    """Chuẩn hoá một giá trị metadata về chuỗi NFC đã bỏ khoảng trắng thừa."""

    if value is None:
        return ""
    normalized = unicodedata.normalize("NFC", str(value)).strip()
    return re.sub(r"\s+", " ", normalized)


def _parse_page_range(value: Any) -> tuple[int | None, int | None]:
    """Parse ``52`` hoặc ``10-49`` từ cột Page."""

    match = re.fullmatch(r"\s*(\d+)\s*(?:[-–]\s*(\d+)\s*)?", _text(value))
    if not match:
        return None, None
    start = int(match.group(1))
    end = int(match.group(2) or start)
    if end < start:
        raise ValueError(f"Page range không hợp lệ: {value!r}")
    return start, end


def _parse_document_date(value: Any) -> tuple[str | None, int | None]:
    """Chuẩn hoá ngày từ CSV về ISO-8601 múi giờ Việt Nam."""

    raw = _text(value)
    if not raw:
        return None, None
    for date_format in ("%d/%m/%Y", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            parsed = datetime.strptime(raw, date_format).replace(tzinfo=VIETNAM_TIMEZONE)
            return parsed.isoformat(), parsed.year
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"Không parse được DateDocument={raw!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=VIETNAM_TIMEZONE)
    return parsed.isoformat(), parsed.year


def _storage_from_row(row: dict[str, str]) -> dict[str, str | None]:
    """Tách bucket và object key từ FilePathMinio + FileNameMinio."""

    file_name = _text(row.get("FileNameMinio"))
    raw_path = _text(row.get("FilePathMinio")).replace("\\", "/").strip("/")
    parts = [part for part in raw_path.split("/") if part]
    bucket = parts[0] if parts else None
    object_parts = parts[1:] if bucket else parts
    if file_name and (not object_parts or object_parts[-1] != file_name):
        object_parts.append(file_name)
    return {
        "provider": "minio",
        "bucket": bucket,
        "object_key": "/".join(object_parts) or None,
    }


def load_metadata_rows(csv_path: Path) -> dict[str, dict[str, str]]:
    """Index CSV metadata theo stem của FileNameMinio, không phân biệt hoa thường."""

    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy metadata CSV: {csv_path.resolve()}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]

    by_file_stem: dict[str, dict[str, str]] = {}
    for row in rows:
        file_name = _text(row.get("FileNameMinio"))
        if not file_name:
            continue
        key = Path(file_name).stem.casefold()
        if key in by_file_stem:
            raise ValueError(f"Metadata CSV có FileNameMinio trùng nhau: {file_name}")
        by_file_stem[key] = row
    return by_file_stem


def _find_text_span(source: str, fragment: str, cursor: int) -> tuple[int, int] | None:
    """Tìm fragment theo thứ tự; fallback toàn văn cho dữ liệu OCR lặp."""

    if not fragment:
        return None
    start = source.find(fragment, cursor)
    if start < 0:
        start = source.find(fragment)
    if start < 0:
        return None
    return start, start + len(fragment)


def _load_source_pages(
    txt_path: Path,
    normalized_document: str,
    source_file_page_start: int | None,
) -> list[dict[str, Any]]:
    """Dựng bản đồ char → OCR page/block từ JSON có cùng stem với TXT."""

    json_path = txt_path.with_suffix(".json")
    if not json_path.is_file():
        return []
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    pages = raw.get("pages") if isinstance(raw, dict) else None
    if not isinstance(pages, list):
        return []

    source_pages: list[dict[str, Any]] = []
    page_cursor = 0
    for fallback_index, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            continue
        pdf_page = int(page.get("page_number") or fallback_index)
        blocks = page.get("blocks") if isinstance(page.get("blocks"), list) else []
        contents = [
            str(block.get("content") or "")
            for block in blocks
            if isinstance(block, dict)
        ]
        page_text = normalize_ocr_txt("\n\n".join(contents))
        page_span = _find_text_span(normalized_document, page_text, page_cursor)
        if page_span is None:
            continue
        page_start, page_end = page_span
        page_cursor = page_end

        mapped_blocks: list[dict[str, int]] = []
        block_cursor = page_start
        # Đồng nhất với OCR parser hiện có: block index fallback là 1-based.
        for block_index, block in enumerate(blocks, start=1):
            if not isinstance(block, dict):
                continue
            block_text = normalize_ocr_txt(str(block.get("content") or ""))
            block_span = _find_text_span(normalized_document, block_text, block_cursor)
            if block_span is None or block_span[0] < page_start or block_span[1] > page_end:
                continue
            block_start_char, block_end_char = block_span
            block_cursor = block_end_char
            mapped_blocks.append(
                {
                    "block_index": block_index,
                    "char_start": block_start_char,
                    "char_end": block_end_char,
                }
            )

        document_page = (
            source_file_page_start + pdf_page - 1
            if source_file_page_start is not None
            else None
        )
        source_pages.append(
            {
                "document_page": document_page,
                "pdf_page": pdf_page,
                "ocr_page_index": pdf_page - 1,
                "char_start": page_start,
                "char_end": page_end,
                "blocks": mapped_blocks,
            }
        )
    return source_pages


def enrich_documents_with_metadata(
    documents: Sequence[Document],
    metadata_csv: Path,
) -> list[Document]:
    """Gắn CSV/JSON provenance và dùng KeyFileId làm document_id chuẩn."""

    rows = load_metadata_rows(metadata_csv)
    enriched: list[Document] = []
    for document in documents:
        if not document.source_path:
            raise ValueError(f"Document {document.document_id!r} thiếu source_path")
        txt_path = Path(document.source_path)
        row = rows.get(txt_path.stem.casefold())
        if row is None:
            raise ValueError(
                f"Không tìm thấy metadata cho {txt_path.name} trong {metadata_csv.resolve()}"
            )

        source_file_page_start, source_file_page_end = _parse_page_range(row.get("Page"))
        document_id = _text(row.get("KeyFileId"))
        if not document_id:
            raise ValueError(f"Dòng metadata của {txt_path.name} thiếu KeyFileId")
        metadata = {
            "source_file": txt_path.name,
            "source_row_id": _text(row.get("Id")) or None,
            "record_id": _text(row.get("RecordId")) or None,
            "document_no": _text(row.get("No")) or None,
            "author": _text(row.get("Author")) or None,
            "document_summary": _text(row.get("Summary")) or None,
            "document_date_raw": _text(row.get("DateDocument")) or None,
            "source_file_page_start": source_file_page_start,
            "source_file_page_end": source_file_page_end,
            "file_id": _text(row.get("FileIdMinio")) or None,
            "file_name": _text(row.get("FileNameMinio")) or None,
            "storage": _storage_from_row(row),
            "source_pages": _load_source_pages(
                txt_path,
                document.text,
                source_file_page_start,
            ),
        }
        enriched.append(
            Document(
                document_id=document_id,
                text=document.text,
                source_path=document.source_path,
                metadata=metadata,
            )
        )
    return enriched


def _slug(value: str) -> str:
    """Đưa model/run/prefix về thành phần tên collection ổn định."""

    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    if not normalized:
        raise ValueError(f"Không thể tạo collection slug từ {value!r}")
    return normalized


def model_slug(model_name: str) -> str:
    """Ví dụ ``BAAI/bge-m3`` -> ``bge_m3``."""

    return _slug(model_name.rsplit("/", maxsplit=1)[-1])


def experiment_id(method: str, model_name: str, run_id: str) -> str:
    """Tạo ID thực nghiệm độc lập với prefix lưu trữ."""

    if method not in METHOD_LENGTH_LABEL:
        raise ValueError(f"Phương pháp không được hỗ trợ: {method}")
    return "__".join(
        (
            _slug(method),
            model_slug(model_name),
            METHOD_LENGTH_LABEL[method],
            _slug(run_id),
        )
    )


def collection_name(
    method: str,
    model_name: str,
    run_id: str,
    prefix: str = DEFAULT_COLLECTION_PREFIX,
) -> str:
    """Tạo tên collection theo ``prefix__experiment_id``."""

    return f"{_slug(prefix)}__{experiment_id(method, model_name, run_id)}"


def create_qdrant_client(url: str, api_key: str | None, timeout: float) -> Any:
    """Khởi tạo Qdrant client mà không ghi API key ra log."""

    from qdrant_client import QdrantClient

    kwargs: dict[str, Any] = {"url": url, "timeout": timeout}
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def embedding_dimension(model: SentenceTransformer) -> int:
    """Đọc dimension từ các phiên bản SentenceTransformer mới/cũ."""

    for method_name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        getter = getattr(model, method_name, None)
        if callable(getter):
            dimension = getter()
            if dimension is not None and int(dimension) > 0:
                return int(dimension)
    raise ValueError("Embedding model không công bố vector dimension hợp lệ")


def _existing_vector_params(client: Any, name: str) -> Any:
    info = client.get_collection(collection_name=name)
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        raise ValueError(
            f"Collection {name!r} dùng named vectors; script cần một unnamed dense vector"
        )
    return vectors


def ensure_collection(
    client: Any,
    name: str,
    vector_size: int,
    *,
    recreate: bool,
) -> None:
    """Tạo/kiểm tra collection; chỉ xoá khi operator truyền ``--recreate``."""

    from qdrant_client.models import Distance, VectorParams

    exists = client.collection_exists(collection_name=name)
    if exists and recreate:
        print(f"[qdrant] Xoá collection theo --recreate: {name}")
        client.delete_collection(collection_name=name)
        exists = False

    if not exists:
        print(f"[qdrant] Tạo collection: {name} (dimension={vector_size}, cosine)")
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        return

    params = _existing_vector_params(client, name)
    actual_size = getattr(params, "size", None)
    if actual_size is not None and int(actual_size) != vector_size:
        raise ValueError(
            f"Collection {name!r} có dimension={actual_size}, nhưng model tạo "
            f"dimension={vector_size}. Dùng run-id khác hoặc --recreate."
        )

    actual_distance = getattr(params, "distance", None)
    if actual_distance is not None and actual_distance != Distance.COSINE:
        raise ValueError(
            f"Collection {name!r} dùng distance={actual_distance}, cần Cosine. "
            "Dùng run-id khác hoặc --recreate."
        )
    print(f"[qdrant] Dùng collection hiện có: {name}")


def _json_safe(value: Any) -> Any:
    """Đổi metadata về các kiểu JSON mà Qdrant payload chấp nhận."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Payload chứa NaN hoặc Infinity")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        return _json_safe(item())
    return str(value)


def _embedded_token_length(model: SentenceTransformer, text: str) -> int:
    """Đếm input token gồm special tokens trước khi model có thể truncate."""

    encoded = model.tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False,
    )
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return len(encoded)


def validate_chunks_for_embedding(
    chunks: Sequence[Chunk],
    model: SentenceTransformer,
) -> list[tuple[int, int]]:
    """Fail sớm nếu chunk rỗng hoặc model sẽ phải truncate âm thầm."""

    max_seq_length = int(getattr(model, "max_seq_length", 0) or 0)
    lengths: list[tuple[int, int]] = []
    for chunk in chunks:
        if not chunk.text.strip():
            raise ValueError(f"Chunk {chunk.chunk_id!r} có nội dung rỗng")
        chunk_tokens = token_length(model.tokenizer, chunk.text)
        embedded_tokens = _embedded_token_length(model, chunk.text)
        if max_seq_length and embedded_tokens > max_seq_length:
            raise ValueError(
                f"Chunk {chunk.chunk_id!r} có {embedded_tokens} embedding tokens, "
                f"vượt model.max_seq_length={max_seq_length}; từ chối truncate âm thầm"
            )
        lengths.append((chunk_tokens, embedded_tokens))
    return lengths


def _chunk_char_span(chunk: Chunk, document: Document) -> tuple[int, int] | None:
    """Lấy char span đã audit hoặc tìm exact text khi tokenizer làm mất offset."""

    if 0 <= chunk.start_char < chunk.end_char <= len(document.text):
        return chunk.start_char, chunk.end_char
    return _find_text_span(document.text, chunk.text, 0)


def _source_provenance(
    chunk: Chunk,
    document: Document,
) -> tuple[int | None, int | None, list[int], list[dict[str, int | None]]]:
    """Map chunk sang page/block provenance bằng char overlap."""

    chunk_span = _chunk_char_span(chunk, document)
    if chunk_span is None:
        return None, None, [], []
    chunk_start, chunk_end = chunk_span
    source_spans: list[dict[str, int | None]] = []

    for page in document.metadata.get("source_pages", []):
        page_start = int(page["char_start"])
        page_end = int(page["char_end"])
        if page_end <= chunk_start or page_start >= chunk_end:
            continue
        overlapping_blocks = [
            block
            for block in page.get("blocks", [])
            if int(block["char_end"]) > chunk_start
            and int(block["char_start"]) < chunk_end
        ]
        block_indexes = [int(block["block_index"]) for block in overlapping_blocks]
        source_spans.append(
            {
                "document_page": page.get("document_page"),
                "pdf_page": page.get("pdf_page"),
                "ocr_page_index": page.get("ocr_page_index"),
                "block_start": min(block_indexes) if block_indexes else None,
                "block_end": max(block_indexes) if block_indexes else None,
            }
        )

    page_numbers = [
        int(span["document_page"])
        for span in source_spans
        if span["document_page"] is not None
    ]
    page_numbers = list(dict.fromkeys(page_numbers))
    return (
        min(page_numbers) if page_numbers else None,
        max(page_numbers) if page_numbers else None,
        page_numbers,
        source_spans,
    )


def _section_number(section_path: Sequence[Any], label: str) -> str | None:
    pattern = re.compile(rf"^{re.escape(label)}\s+([^\s.:)]+)", re.IGNORECASE)
    for part in section_path:
        match = pattern.match(_text(part))
        if match:
            return match.group(1)
    return None


def _structural_metadata(
    chunk: Chunk,
) -> tuple[str, list[str], str | None, str | None, str | None, str | None]:
    """Chuẩn hoá chunk type/path/title/Điều/Khoản/Điểm cho mọi method."""

    raw_path = chunk.metadata.get("section_path") or []
    if isinstance(raw_path, str):
        section_path = [_text(raw_path)]
    else:
        section_path = [_text(part) for part in raw_path if _text(part)]

    chunk_type = _text(
        chunk.metadata.get("node_type") or chunk.metadata.get("chunk_type")
    ).lower()
    first_line = next(
        (_text(line) for line in chunk.text.splitlines() if _text(line)),
        "",
    )
    inferred_patterns = (
        ("article", re.compile(r"^Điều\s+(\d+[A-Za-z]?)\b", re.IGNORECASE), "Điều"),
        ("clause", re.compile(r"^(\d{1,3})[.)]\s+"), "Khoản"),
        ("point", re.compile(r"^([a-zđ])[.)]\s+", re.IGNORECASE), "Điểm"),
    )
    if not chunk_type:
        if first_line.startswith("Bảng |"):
            chunk_type = "table_row"
        else:
            for inferred_type, pattern, label in inferred_patterns:
                match = pattern.match(first_line)
                if match:
                    chunk_type = inferred_type
                    if not section_path:
                        section_path = [f"{label} {match.group(1)}"]
                    break
    if not chunk_type:
        chunk_type = "text"

    section_title = (
        first_line
        if chunk_type in {"article", "clause", "point", "table", "table_row"}
        else None
    )
    article_no = _section_number(section_path, "Điều")
    clause_no = _section_number(section_path, "Khoản")
    point_no = _section_number(section_path, "Điểm")
    if article_no is None and chunk_type == "article":
        match = re.match(r"^Điều\s+(\d+[A-Za-z]?)\b", first_line, re.IGNORECASE)
        article_no = match.group(1) if match else None
    if clause_no is None and chunk_type == "clause":
        match = re.match(r"^(\d{1,3})[.)]\s+", first_line)
        clause_no = match.group(1) if match else None
    if point_no is None and chunk_type == "point":
        match = re.match(r"^([a-zđ])[.)]\s+", first_line, re.IGNORECASE)
        point_no = match.group(1).lower() if match else None
    return chunk_type, section_path, section_title, article_no, clause_no, point_no


def stable_chunk_uuid(chunk: Chunk) -> str:
    """Sinh UUID5 ổn định từ document, method, source chunk ID và content hash."""

    try:
        namespace = uuid.UUID(chunk.document_id)
    except (ValueError, TypeError, AttributeError):
        namespace = uuid.uuid5(uuid.NAMESPACE_URL, chunk.document_id)
    content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    return str(
        uuid.uuid5(
            namespace,
            f"{chunk.chunk_method}:{chunk.chunk_id}:{content_hash}",
        )
    )


def build_payload(
    chunk: Chunk,
    document: Document,
    *,
    chunk_uuid: str,
    chunk_index: int,
    token_count: int,
    ocr_version: str,
) -> dict[str, Any]:
    """Tạo đúng payload ``rag_payload_v1`` từ CSV, chunk và OCR provenance."""

    metadata = document.metadata
    document_date, document_year = _parse_document_date(metadata.get("document_date_raw"))
    page_start, page_end, page_numbers, source_spans = _source_provenance(chunk, document)
    (
        chunk_type,
        section_path,
        section_title,
        article_no,
        clause_no,
        point_no,
    ) = _structural_metadata(chunk)
    parser_name = _text(chunk.metadata.get("parser")) or {
        "fixed": "none",
        "recursive": "recursive_separator_v1",
        "semantic": "semantic_atomic_unit_v1",
        "sahc": "vietnamese_legal_txt_heuristic_v1",
    }.get(chunk.chunk_method, "unknown")

    return _json_safe(
        {
            "schema_version": PAYLOAD_SCHEMA_VERSION,
            "document_id": document.document_id,
            "source_row_id": metadata.get("source_row_id"),
            "record_id": metadata.get("record_id"),
            "document_no": metadata.get("document_no"),
            "document_no_norm": _text(metadata.get("document_no")) or None,
            "author": metadata.get("author"),
            "author_norm": _text(metadata.get("author")).upper() or None,
            "document_date": document_date,
            "document_year": document_year,
            "document_summary": metadata.get("document_summary"),
            "chunk_id": chunk_uuid,
            "chunk_index": chunk_index,
            "text": chunk.text,
            "chunk_type": chunk_type,
            "section_path": section_path,
            "section_title": section_title,
            "article_no": article_no,
            "clause_no": clause_no,
            "point_no": point_no,
            "token_count": token_count,
            "page_start": page_start,
            "page_end": page_end,
            "page_numbers": page_numbers,
            "source_file_page_start": metadata.get("source_file_page_start"),
            "source_file_page_end": metadata.get("source_file_page_end"),
            "file_id": metadata.get("file_id"),
            "file_name": metadata.get("file_name"),
            "storage": metadata.get("storage"),
            "source_spans": source_spans,
            "chunk_hash": (
                f"sha256:{hashlib.sha256(chunk.text.encode('utf-8')).hexdigest()}"
            ),
            "pipeline": {
                "ocr_version": ocr_version,
                "parser": parser_name,
                "chunker": chunk.chunk_method,
                "chunker_version": CHUNKER_VERSION,
            },
        }
    )


def _batches(items: Sequence[Any], batch_size: int) -> Iterable[tuple[int, Sequence[Any]]]:
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def index_method(
    client: Any | None,
    model: SentenceTransformer,
    chunks: Sequence[Chunk],
    documents: Sequence[Document],
    *,
    method: str,
    model_name: str,
    run_id: str,
    collection_prefix: str,
    batch_size: int,
    recreate: bool,
    dry_run: bool,
    ocr_version: str,
) -> IndexResult:
    """Encode và upsert toàn bộ chunk của một method theo từng batch."""

    from qdrant_client.models import PointStruct

    if not chunks:
        raise ValueError(f"Phương pháp {method!r} không tạo ra chunk nào")

    dimension = embedding_dimension(model)
    name = collection_name(method, model_name, run_id, collection_prefix)
    experiment = experiment_id(method, model_name, run_id)
    lengths = validate_chunks_for_embedding(chunks, model)
    document_by_id = {document.document_id: document for document in documents}
    document_counts: dict[str, int] = {}
    chunk_indexes: list[int] = []
    for chunk in chunks:
        chunk_indexes.append(document_counts.get(chunk.document_id, 0))
        document_counts[chunk.document_id] = chunk_indexes[-1] + 1

    if not dry_run:
        if client is None:
            raise ValueError("Thiếu Qdrant client khi dry_run=False")
        ensure_collection(client, name, dimension, recreate=recreate)

    indexed = 0
    for start, batch in _batches(chunks, batch_size):
        texts = [chunk.text for chunk in batch]
        vectors = np.asarray(
            model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape != (len(batch), dimension):
            raise ValueError(
                f"Model trả shape={vectors.shape}; cần ({len(batch)}, {dimension})"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Embedding chứa NaN hoặc Infinity")

        points = []
        for local_index, (chunk, vector) in enumerate(zip(batch, vectors, strict=True)):
            result_index = start + local_index
            chunk_index = chunk_indexes[result_index]
            document = document_by_id.get(chunk.document_id)
            if document is None:
                raise ValueError(f"Không tìm thấy document của chunk {chunk.chunk_id!r}")
            token_count, _ = lengths[result_index]
            point_id = stable_chunk_uuid(chunk)
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=build_payload(
                        chunk,
                        document,
                        chunk_uuid=point_id,
                        chunk_index=chunk_index,
                        token_count=token_count,
                        ocr_version=ocr_version,
                    ),
                )
            )

        if not dry_run:
            client.upsert(collection_name=name, points=points, wait=True)
        indexed += len(points)
        action = "đã kiểm tra" if dry_run else "đã upsert"
        print(f"[{method}] {action} {indexed}/{len(chunks)} chunks -> {name}")

    return IndexResult(
        method=method,
        experiment_id=experiment,
        collection_name=name,
        chunk_count=indexed,
        vector_dimension=dimension,
        dry_run=dry_run,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chunk TXT, tạo BGE-M3 embedding và lưu mỗi method vào collection riêng."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/file_contents"),
        help="Thư mục chứa các file .txt (mặc định: data/file_contents)",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=DEFAULT_METADATA_CSV,
        help="CSV metadata ánh xạ theo FileNameMinio (mặc định: data/documents.csv)",
    )
    parser.add_argument(
        "--method",
        nargs="+",
        choices=CHUNK_METHODS,
        default=list(CHUNK_METHODS),
        help="Một hoặc nhiều phương pháp; mặc định chạy cả bốn",
    )
    parser.add_argument("--model", default=BGE_M3_MODEL, help="SentenceTransformer model ID")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID, help="Run ID trong tên collection")
    parser.add_argument(
        "--collection-prefix",
        default=DEFAULT_COLLECTION_PREFIX,
        help="Prefix collection (mặc định: rag)",
    )
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_URL", SERVERQDRANT),
        help="Qdrant URL (mặc định: QDRANT_URL hoặc SERVERQDRANT trong main.py)",
    )
    parser.add_argument(
        "--qdrant-api-key",
        default=os.environ.get("QDRANT_API_KEY"),
        help="API key; nên đặt bằng biến môi trường QDRANT_API_KEY",
    )
    parser.add_argument("--qdrant-timeout", type=float, default=60.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--ocr-version",
        default="v2.1",
        help="Giá trị pipeline.ocr_version ghi vào payload (mặc định: v2.1)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="XOÁ và tạo lại collection của các method đã chọn",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Vẫn chunk + embed + validate nhưng không kết nối/ghi Qdrant",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, IndexResult]:
    args = build_parser().parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError("--batch-size phải lớn hơn 0")
    if args.qdrant_timeout <= 0:
        raise ValueError("--qdrant-timeout phải lớn hơn 0")

    paths = sorted(path for path in args.input_dir.glob("*.txt") if path.is_file())
    if not paths:
        raise ValueError(f"Không tìm thấy file .txt trong {args.input_dir.resolve()}")
    documents = load_documents(paths)
    if not documents:
        raise ValueError("Không có document hợp lệ sau bước chuẩn hoá")
    documents = enrich_documents_with_metadata(documents, args.metadata_csv)

    print(f"[model] Đang tải: {args.model}")
    model = SentenceTransformer(args.model)
    chunkers = create_chunkers(model, semantic_model_name=args.model)
    client = None
    if not args.dry_run:
        print(f"[qdrant] Kết nối: {args.qdrant_url}")
        client = create_qdrant_client(
            args.qdrant_url,
            args.qdrant_api_key,
            args.qdrant_timeout,
        )

    results: dict[str, IndexResult] = {}
    for method in args.method:
        print(f"[{method}] Đang tạo chunks từ {len(documents)} documents")
        chunks = run_chunker(chunkers[method], documents)
        results[method] = index_method(
            client,
            model,
            chunks,
            documents,
            method=method,
            model_name=args.model,
            run_id=args.run_id,
            collection_prefix=args.collection_prefix,
            batch_size=args.batch_size,
            recreate=args.recreate,
            dry_run=args.dry_run,
            ocr_version=args.ocr_version,
        )

    print("\nHoàn tất:")
    for result in results.values():
        mode = "dry-run" if result.dry_run else "Qdrant"
        print(
            f"- {result.method}: {result.chunk_count} vectors, "
            f"dimension={result.vector_dimension}, {mode}, {result.collection_name}"
        )
    return results


if __name__ == "__main__":
    main()
