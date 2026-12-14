"""Web UI kiểm thử Hybrid RAG theo Chunking Method × Generation Model.

Chạy từ thư mục gốc dự án::

    env/python.exe services/app_demo.py

Cấu hình dịch vụ bằng biến môi trường::

    QDRANT_URL=http://14.225.210.182:6333
    QDRANT_API_KEY=
    NEO4J_URI=bolt://localhost:7687
    NEO4J_USER=neo4j
    NEO4J_PASSWORD=...
    APP_PRELOAD_EMBEDDING=true
    APP_PRELOAD_QDRANT=true
    APP_EMBEDDING_LOCAL_FILES_ONLY=true
    LLM_MODEL_CACHE_DIR=E:/Master/Project_master/rag_project_eiu/models

Ứng dụng không kết nối Qdrant/Neo4j và không tải model khi import. Mọi tài nguyên
được khởi tạo lazy hoặc preload theo cấu hình. Mỗi request chỉ dùng đúng một
chunking method và một generation model; query embedding được tái sử dụng khi
người dùng giữ nguyên câu hỏi để so sánh giữa các collection.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gc
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback
from typing import Any, Literal
from urllib.parse import urlparse


LOGGER = logging.getLogger("hybrid_rag_demo")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLM_MODEL_CACHE_DIR = PROJECT_ROOT / "models"

CHUNK_METHODS = ("fixed", "recursive", "semantic", "sahc")
METHOD_LENGTH_LABEL = {
    "fixed": "512",
    "recursive": "512",
    "semantic": "dynamic",
    "sahc": "dynamic",
}


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    label: str
    group: str
    prompt_style: Literal["chat", "plain", "gemma"]
    trust_remote_code: bool = False
    warning: str | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    spec.model_id: spec
    for spec in (
        ModelSpec(
            model_id="vinai/PhoGPT-4B-Chat",
            label="PhoGPT 4B Chat",
            group="Tiếng Việt",
            prompt_style="chat",
            trust_remote_code=True,
        ),
        ModelSpec(
            model_id="phamhai/Llama-3.2-3B-Instruct-Frog",
            label="Llama 3.2 Frog 3B",
            group="Tiếng Việt / RAG",
            prompt_style="chat",
        ),
        ModelSpec(
            model_id="vilm/vietcuna-3b-v2",
            label="Vietcuna 3B v2",
            group="Tiếng Việt",
            prompt_style="plain",
        ),
        ModelSpec(
            model_id="openbmb/MiniCPM3-4B",
            label="MiniCPM3 4B",
            group="Đa ngôn ngữ",
            prompt_style="chat",
            trust_remote_code=True,
        ),
        ModelSpec(
            model_id="google/gemma-3-4b-it",
            label="Gemma 3 4B IT",
            group="Đa ngôn ngữ",
            prompt_style="gemma",
            warning="Cần chấp nhận Gemma license và đăng nhập Hugging Face.",
        ),
    )
}

EVENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "DISCIPLINARY_ACTION": ("kỷ luật", "khiển trách", "cảnh cáo", "đình chỉ"),
    "REWARD": ("khen thưởng", "tuyên dương", "khen"),
    "DECISION": ("quyết định", "áp dụng", "ban hành"),
}

NO_ANSWER_MESSAGE = "Không đủ dữ liệu trong context."
SYSTEM_RULES = f"""Bạn là trợ lý hỏi đáp văn bản hành chính tiếng Việt.

Quy tắc bắt buộc:
- Chỉ sử dụng bằng chứng trong CONTEXT; không dùng kiến thức bên ngoài.
- Không suy đoán hoặc tự bổ sung tên người, số văn bản, ngày tháng.
- Trả lời bằng tiếng Việt, ngắn gọn và đúng trọng tâm.
- Mỗi kết luận phải kèm ít nhất một mã bằng chứng [E#].
- Khi OCR mâu thuẫn với metadata, ưu tiên metadata và nêu rõ có mâu thuẫn.
- Nếu context không đủ bằng chứng, chỉ trả lời: \"{NO_ANSWER_MESSAGE}\""""


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    value = default if raw is None else int(raw)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} phải nằm trong [{minimum}, {maximum}], nhận {value}")
    return value


def _env_float(name: str, default: float, *, minimum: float) -> float:
    raw = os.getenv(name)
    value = default if raw is None else float(raw)
    if value < minimum:
        raise ValueError(f"{name} phải >= {minimum}, nhận {value}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} phải là true/false, nhận {raw!r}")


@dataclass(frozen=True, slots=True)
class Settings:
    host: str
    port: int
    qdrant_url: str
    qdrant_api_key: str | None
    qdrant_timeout: float
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str | None
    embedding_model: str
    llm_model_cache_dir: Path
    collection_prefix: str
    run_id: str
    default_top_k: int
    default_max_context_chars: int
    default_max_new_tokens: int
    max_input_tokens: int
    query_embedding_cache_size: int
    preload_embedding: bool
    preload_qdrant_client: bool
    embedding_local_files_only: bool

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.getenv("APP_DEMO_HOST", "127.0.0.1"),
            port=_env_int("APP_DEMO_PORT", 8005, minimum=1, maximum=65535),
            qdrant_url=os.getenv("QDRANT_URL", "http://14.225.210.182:6333"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            qdrant_timeout=_env_float("QDRANT_TIMEOUT", 60.0, minimum=0.1),
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD") or None,
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
            llm_model_cache_dir=Path(
                os.getenv("LLM_MODEL_CACHE_DIR", str(DEFAULT_LLM_MODEL_CACHE_DIR))
            ).expanduser().resolve(),
            collection_prefix=os.getenv("QDRANT_COLLECTION_PREFIX", "rag"),
            run_id=os.getenv("QDRANT_RUN_ID", "r001"),
            default_top_k=_env_int("APP_TOP_K", 5, minimum=1, maximum=50),
            default_max_context_chars=_env_int(
                "APP_MAX_CONTEXT_CHARS", 8_000, minimum=1_000, maximum=100_000
            ),
            default_max_new_tokens=_env_int(
                "APP_MAX_NEW_TOKENS", 256, minimum=32, maximum=4_096
            ),
            max_input_tokens=_env_int(
                "APP_MAX_INPUT_TOKENS", 8_192, minimum=512, maximum=131_072
            ),
            query_embedding_cache_size=_env_int(
                "APP_QUERY_CACHE_SIZE", 256, minimum=1, maximum=10_000
            ),
            preload_embedding=_env_bool("APP_PRELOAD_EMBEDDING", True),
            preload_qdrant_client=_env_bool("APP_PRELOAD_QDRANT", True),
            embedding_local_files_only=_env_bool(
                "APP_EMBEDDING_LOCAL_FILES_ONLY", True
            ),
        )


SETTINGS = Settings.from_env()


def _slug(value: str) -> str:
    result = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    if not result:
        raise ValueError(f"Không thể tạo slug từ {value!r}")
    return result


def collection_name(method: str, settings: Settings = SETTINGS) -> str:
    """Sinh đúng tên collection mà ``index_qdrant.py`` đã tạo."""

    if method not in CHUNK_METHODS:
        raise ValueError(f"Chunking method không hợp lệ: {method!r}")
    model_slug = _slug(settings.embedding_model.rsplit("/", maxsplit=1)[-1])
    experiment_id = "__".join(
        (method, model_slug, METHOD_LENGTH_LABEL[method], _slug(settings.run_id))
    )
    return f"{_slug(settings.collection_prefix)}__{experiment_id}"


@dataclass(frozen=True, slots=True)
class AskRequest:
    question: str
    chunk_method: str
    model_id: str
    use_knowledge_graph: bool
    top_k: int
    max_context_chars: int
    max_new_tokens: int

    @classmethod
    def parse(cls, payload: Mapping[str, Any], settings: Settings = SETTINGS) -> "AskRequest":
        question = str(payload.get("question") or "").strip()
        if not question:
            raise ValueError("Vui lòng nhập câu hỏi.")
        if len(question) > 4_000:
            raise ValueError("Câu hỏi không được vượt quá 4.000 ký tự.")

        chunk_method = str(payload.get("chunk_method") or "").strip().lower()
        if chunk_method not in CHUNK_METHODS:
            raise ValueError(
                f"chunk_method phải thuộc: {', '.join(CHUNK_METHODS)}"
            )

        model_id = str(payload.get("model_id") or "").strip()
        if not model_id:
            raise ValueError("Phải chọn một model sinh câu trả lời.")
        if model_id not in MODEL_SPECS:
            raise ValueError(f"Model không được hỗ trợ: {model_id}")

        top_k = _bounded_request_int(
            payload.get("top_k", settings.default_top_k),
            name="top_k",
            minimum=1,
            maximum=50,
        )
        max_context_chars = _bounded_request_int(
            payload.get("max_context_chars", settings.default_max_context_chars),
            name="max_context_chars",
            minimum=1_000,
            maximum=100_000,
        )
        max_new_tokens = _bounded_request_int(
            payload.get("max_new_tokens", settings.default_max_new_tokens),
            name="max_new_tokens",
            minimum=32,
            maximum=4_096,
        )
        return cls(
            question=question,
            chunk_method=chunk_method,
            model_id=model_id,
            use_knowledge_graph=_strict_bool(
                payload.get("use_knowledge_graph", False),
                name="use_knowledge_graph",
            ),
            top_k=top_k,
            max_context_chars=max_context_chars,
            max_new_tokens=max_new_tokens,
        )


def _bounded_request_int(value: Any, *, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} phải là số nguyên")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là số nguyên") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{name} phải nằm trong [{minimum}, {maximum}]")
    return parsed


def _strict_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} phải là boolean")


@dataclass(frozen=True, slots=True)
class GraphDecision:
    route: str
    person: str | None = None
    event_type: str | None = None
    document_ids: tuple[str, ...] = ()


class KnowledgeGraphRetriever:
    """Định tuyến câu hỏi và lấy candidate document từ Neo4j."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._driver: Any | None = None
        self._lock = threading.Lock()

    def _get_driver(self) -> Any:
        if not self._settings.neo4j_password:
            raise RuntimeError(
                "Knowledge Graph đang bật nhưng thiếu biến môi trường NEO4J_PASSWORD."
            )
        with self._lock:
            if self._driver is None:
                from neo4j import GraphDatabase

                self._driver = GraphDatabase.driver(
                    self._settings.neo4j_uri,
                    auth=(self._settings.neo4j_user, self._settings.neo4j_password),
                )
                self._driver.verify_connectivity()
        return self._driver

    @staticmethod
    def detect_event_type(question: str) -> str | None:
        normalized = question.casefold()
        for event_type, keywords in EVENT_KEYWORDS.items():
            if any(keyword in normalized for keyword in keywords):
                return event_type
        return None

    @staticmethod
    def _detect_person(session: Any, question: str) -> str | None:
        record = session.run(
            """
            MATCH (p:Person)
            WHERE p.name IS NOT NULL
              AND toLower($question) CONTAINS toLower(p.name)
            RETURN p.name AS name
            ORDER BY size(p.name) DESC
            LIMIT 1
            """,
            question=question,
        ).single()
        return str(record["name"]) if record and record.get("name") else None

    @staticmethod
    def _document_query(route: str) -> str:
        queries = {
            "PERSON_EVENT": """
                MATCH (p:Person {name: $person})
                <-[:APPLIES_TO]-(e:Event {type: $event_type})
                <-[:DESCRIBES]-(d:Document)
                WITH DISTINCT coalesce(d.id, d.document_id) AS document_id
                WHERE document_id IS NOT NULL
                RETURN toString(document_id) AS document_id
            """,
            "PERSON_ONLY": """
                MATCH (p:Person {name: $person})
                <-[:APPLIES_TO]-(e:Event)
                <-[:DESCRIBES]-(d:Document)
                WITH DISTINCT coalesce(d.id, d.document_id) AS document_id
                WHERE document_id IS NOT NULL
                RETURN toString(document_id) AS document_id
            """,
            "EVENT_ONLY": """
                MATCH (e:Event {type: $event_type})
                <-[:DESCRIBES]-(d:Document)
                WITH DISTINCT coalesce(d.id, d.document_id) AS document_id
                WHERE document_id IS NOT NULL
                RETURN toString(document_id) AS document_id
            """,
        }
        return queries[route]

    @lru_cache(maxsize=256)
    def retrieve(self, question: str) -> GraphDecision:
        """Cache route/candidate theo câu hỏi để đổi collection không query Neo4j lại."""

        driver = self._get_driver()
        event_type = self.detect_event_type(question)
        with driver.session() as session:
            person = self._detect_person(session, question)
            if person and event_type:
                route = "PERSON_EVENT"
            elif person:
                route = "PERSON_ONLY"
            elif event_type:
                route = "EVENT_ONLY"
            else:
                return GraphDecision(route="VECTOR_ONLY")

            records = session.run(
                self._document_query(route),
                person=person,
                event_type=event_type,
            )
            document_ids = tuple(
                dict.fromkeys(
                    str(record["document_id"])
                    for record in records
                    if record.get("document_id") is not None
                )
            )

        return GraphDecision(
            route=route if document_ids else f"{route}_EMPTY_FALLBACK",
            person=person,
            event_type=event_type,
            document_ids=document_ids,
        )

    def close(self) -> None:
        self.retrieve.cache_clear()
        with self._lock:
            if self._driver is not None:
                self._driver.close()
                self._driver = None


KG_RETRIEVER = KnowledgeGraphRetriever(SETTINGS)


@lru_cache(maxsize=1)
def get_qdrant_client() -> Any:
    from qdrant_client import QdrantClient

    kwargs: dict[str, Any] = {
        "url": SETTINGS.qdrant_url,
        "timeout": SETTINGS.qdrant_timeout,
    }
    if SETTINGS.qdrant_api_key:
        kwargs["api_key"] = SETTINGS.qdrant_api_key
    return QdrantClient(**kwargs)


@lru_cache(maxsize=1)
def get_embedder() -> Any:
    from sentence_transformers import SentenceTransformer

    LOGGER.info("Loading embedding model: %s", SETTINGS.embedding_model)
    model_source = SETTINGS.embedding_model
    if SETTINGS.embedding_local_files_only and not os.path.exists(model_source):
        # Resolve thành đường dẫn snapshot local. Truyền repo ID trực tiếp cho
        # Transformers 4.57.x vẫn có thể gọi Hugging Face model_info dù đã đặt
        # local_files_only=True, gây retry mạng dài khi khởi động.
        from huggingface_hub import snapshot_download

        try:
            model_source = snapshot_download(
                repo_id=model_source,
                local_files_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Không tìm thấy embedding model {SETTINGS.embedding_model!r} "
                "trong Hugging Face cache. Đặt APP_EMBEDDING_LOCAL_FILES_ONLY=false "
                "để cho phép tải model."
            ) from exc
    return SentenceTransformer(
        model_source,
        local_files_only=SETTINGS.embedding_local_files_only,
    )


_QUERY_VECTOR_CACHE: OrderedDict[str, tuple[float, ...]] = OrderedDict()
_QUERY_EMBEDDING_LOCK = threading.Lock()


def embed_query(question: str) -> tuple[list[float], bool, float]:
    """Encode một lần cho cùng câu hỏi khi so sánh nhiều chunk collections."""

    cache_key = _normalize_text(question)
    started = time.perf_counter()
    with _QUERY_EMBEDDING_LOCK:
        cached = _QUERY_VECTOR_CACHE.get(cache_key)
        if cached is not None:
            _QUERY_VECTOR_CACHE.move_to_end(cache_key)
            return list(cached), True, (time.perf_counter() - started) * 1_000

        vector = get_embedder().encode(
            cache_key,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        cached_vector = tuple(float(value) for value in vector.tolist())
        _QUERY_VECTOR_CACHE[cache_key] = cached_vector
        _QUERY_VECTOR_CACHE.move_to_end(cache_key)
        while len(_QUERY_VECTOR_CACHE) > SETTINGS.query_embedding_cache_size:
            _QUERY_VECTOR_CACHE.popitem(last=False)
        return list(cached_vector), False, (time.perf_counter() - started) * 1_000


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    hits: tuple[Any, ...]
    collection: str
    graph: GraphDecision
    elapsed_ms: float
    graph_ms: float
    embedding_ms: float
    embedding_cache_hit: bool
    qdrant_ms: float


def retrieve(request: AskRequest) -> RetrievalResult:
    """Dense retrieval, có thể dùng candidate document từ Neo4j làm filter."""

    from qdrant_client.models import FieldCondition, Filter, MatchAny

    started = time.perf_counter()
    graph_started = time.perf_counter()
    graph = (
        KG_RETRIEVER.retrieve(request.question)
        if request.use_knowledge_graph
        else GraphDecision(route="DISABLED")
    )
    graph_ms = (time.perf_counter() - graph_started) * 1_000

    query_vector, embedding_cache_hit, embedding_ms = embed_query(request.question)
    query_filter = None
    if graph.document_ids:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=list(graph.document_ids)),
                )
            ]
        )

    selected_collection = collection_name(request.chunk_method)
    qdrant_started = time.perf_counter()
    points = get_qdrant_client().query_points(
        collection_name=selected_collection,
        query=query_vector,
        query_filter=query_filter,
        limit=request.top_k,
        with_payload=True,
        with_vectors=False,
    ).points
    qdrant_ms = (time.perf_counter() - qdrant_started) * 1_000
    return RetrievalResult(
        hits=tuple(points),
        collection=selected_collection,
        graph=graph,
        elapsed_ms=(time.perf_counter() - started) * 1_000,
        graph_ms=graph_ms,
        embedding_ms=embedding_ms,
        embedding_cache_hit=embedding_cache_hit,
        qdrant_ms=qdrant_ms,
    )


def _payload(hit: Any) -> Mapping[str, Any]:
    if isinstance(hit, Mapping):
        payload = hit.get("payload", {})
    else:
        payload = getattr(hit, "payload", {})
    return payload if isinstance(payload, Mapping) else {}


def _score(hit: Any) -> float | None:
    value = hit.get("score") if isinstance(hit, Mapping) else getattr(hit, "score", None)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _first(payload: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return value
    return default


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _source_name(payload: Mapping[str, Any]) -> str:
    file_name = _first(payload, "file_name", "FileNameMinio")
    if file_name:
        return str(file_name)
    storage = payload.get("storage")
    if isinstance(storage, Mapping):
        bucket = storage.get("bucket")
        object_key = storage.get("object_key")
        if bucket and object_key:
            return f"minio://{bucket}/{object_key}"
    return "N/A"


def build_context(
    hits: Sequence[Any],
    *,
    max_chars: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Đóng gói payload ``rag_payload_v1`` thành evidence có citation ổn định."""

    blocks: list[str] = []
    evidences: list[dict[str, Any]] = []
    seen: set[str] = set()
    used_chars = 0

    for hit in hits:
        payload = _payload(hit)
        text = _normalize_text(_first(payload, "text", "chunk_text", default=""))
        if not text:
            continue
        dedupe_key = str(_first(payload, "chunk_id", default=text[:300])).casefold()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        evidence_id = f"E{len(evidences) + 1}"
        score = _score(hit)
        document_id = str(_first(payload, "document_id", "doc_id", default="N/A"))
        document_no = str(_first(payload, "document_no", "doc_no", "No", default="N/A"))
        document_date = str(
            _first(payload, "document_date", "date", "DateDocument", default="N/A")
        )
        summary = _normalize_text(
            _first(payload, "document_summary", "summary", default="N/A")
        )
        page_start = _first(payload, "page_start", "Page", default="N/A")
        page_end = _first(payload, "page_end", default=page_start)
        page_label = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        source = _source_name(payload)
        score_label = f"{score:.6f}" if score is not None else "N/A"

        header = (
            f"[{evidence_id}]\n"
            f"document_id: {document_id}\n"
            f"so_van_ban: {document_no}\n"
            f"ngay_ban_hanh: {document_date}\n"
            f"tom_tat: {summary or 'N/A'}\n"
            f"trang: {page_label}\n"
            f"nguon: {source}\n"
            f"retrieval_score: {score_label}\n"
            "noi_dung: "
        )
        separator_cost = 5 if blocks else 0
        remaining = max_chars - used_chars - len(header) - separator_cost
        if remaining <= 0:
            break
        clipped_text = text if len(text) <= remaining else text[:remaining].rsplit(" ", 1)[0]
        clipped_text = clipped_text.strip()
        if not clipped_text:
            break
        block = header + clipped_text
        blocks.append(block)
        used_chars += len(block) + separator_cost
        evidences.append(
            {
                "evidence_id": evidence_id,
                "document_id": document_id,
                "document_no": document_no,
                "document_date": document_date,
                "page": page_label,
                "source": source,
                "score": score,
                "chunk_id": _first(payload, "chunk_id"),
                "chunk_index": _first(payload, "chunk_index"),
            }
        )
        if clipped_text != text:
            break

    return "\n\n---\n\n".join(blocks), evidences


@dataclass(frozen=True, slots=True)
class PromptBundle:
    messages: tuple[dict[str, str], ...]
    raw_prompt: str
    strategy: str


def _rag_user_content(question: str, context: str) -> str:
    return f"""CONTEXT:
{context}

CÂU HỎI:
{question}

YÊU CẦU ĐẦU RA:
Trả lời trực tiếp bằng tiếng Việt và gắn [E#] ngay sau từng kết luận."""


def build_prompt(model_id: str, question: str, context: str) -> PromptBundle:
    """Tạo prompt adapter riêng theo chat/base template của từng model."""

    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        raise ValueError(f"Model không được hỗ trợ: {model_id}")
    user_content = _rag_user_content(question, context)

    if model_id == "vinai/PhoGPT-4B-Chat":
        messages = (
            {"role": "system", "content": SYSTEM_RULES},
            {"role": "user", "content": user_content},
        )
        raw_prompt = f"{SYSTEM_RULES}\n\n{user_content}\n\nTrả lời:"
        return PromptBundle(messages, raw_prompt, "phogpt_chat_template")

    if model_id == "phamhai/Llama-3.2-3B-Instruct-Frog":
        messages = (
            {"role": "system", "content": SYSTEM_RULES},
            {"role": "user", "content": user_content},
        )
        raw_prompt = f"{SYSTEM_RULES}\n\n{user_content}\n\nTrợ lý:"
        return PromptBundle(messages, raw_prompt, "llama3_chat_template")

    if model_id == "vilm/vietcuna-3b-v2":
        raw_prompt = f"""### Hướng dẫn:
{SYSTEM_RULES}

### Dữ liệu truy xuất:
{context}

### Câu hỏi:
{question}

### Trả lời:
"""
        return PromptBundle((), raw_prompt, "vietcuna_plain_completion")

    if model_id == "Qwen/Qwen2.5-3B":
        raw_prompt = f"""Nhiệm vụ: hoàn thành câu trả lời hỏi đáp có căn cứ.

{SYSTEM_RULES}

{user_content}

Câu trả lời có căn cứ:
"""
        return PromptBundle((), raw_prompt, "qwen_base_completion")

    if model_id == "openbmb/MiniCPM3-4B":
        bilingual_system = (
            SYSTEM_RULES
            + "\nFollow the Vietnamese evidence-grounded QA rules exactly; "
            "never answer from parametric knowledge."
        )
        messages = (
            {"role": "system", "content": bilingual_system},
            {"role": "user", "content": user_content},
        )
        raw_prompt = f"{bilingual_system}\n\n{user_content}\n\nAssistant:"
        return PromptBundle(messages, raw_prompt, "minicpm3_chat_template")

    # Gemma chat template không nhận system role một cách nhất quán; gộp toàn bộ
    # chỉ dẫn vào một user message rồi để processor áp dụng template chính thức.
    gemma_content = f"{SYSTEM_RULES}\n\n{user_content}"
    messages = ({"role": "user", "content": gemma_content},)
    return PromptBundle(messages, gemma_content, "gemma3_processor_chat_template")


@dataclass(slots=True)
class LoadedRuntime:
    spec: ModelSpec
    tokenizer_or_processor: Any
    model: Any
    device: str


_RUNTIME: LoadedRuntime | None = None
_INFERENCE_LOCK = threading.Lock()


def detect_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _dtype_for_device(device: str) -> Any:
    import torch

    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def _pretrained_kwargs(spec: ModelSpec) -> dict[str, Any]:
    """Tham số chung để mọi artifact Hugging Face nằm trong cache dự án."""

    kwargs: dict[str, Any] = {
        "cache_dir": str(SETTINGS.llm_model_cache_dir),
    }
    if spec.trust_remote_code:
        kwargs["trust_remote_code"] = True
    return kwargs


def _model_kwargs(spec: ModelSpec, device: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        **_pretrained_kwargs(spec),
        "dtype": _dtype_for_device(device),
        "low_cpu_mem_usage": True,
    }
    if device == "cuda":
        kwargs["device_map"] = "auto"
    return kwargs


def _load_runtime(spec: ModelSpec) -> LoadedRuntime:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    SETTINGS.llm_model_cache_dir.mkdir(parents=True, exist_ok=True)
    device = detect_device()
    kwargs = _model_kwargs(spec, device)
    LOGGER.info(
        "Loading generation model %s on %s (cache: %s)",
        spec.model_id,
        device,
        SETTINGS.llm_model_cache_dir,
    )

    if spec.prompt_style == "gemma":
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(
            spec.model_id,
            **_pretrained_kwargs(spec),
        )
        model = Gemma3ForConditionalGeneration.from_pretrained(spec.model_id, **kwargs)
        tokenizer_or_processor = processor
    else:
        tokenizer_kwargs = {
            **_pretrained_kwargs(spec),
            "use_fast": True,
        }
        tokenizer = AutoTokenizer.from_pretrained(spec.model_id, **tokenizer_kwargs)
        model = AutoModelForCausalLM.from_pretrained(spec.model_id, **kwargs)
        tokenizer_or_processor = tokenizer

    if device != "cuda":
        model = model.to(device)
    model.eval()
    return LoadedRuntime(spec, tokenizer_or_processor, model, device)


def _release_runtime() -> None:
    global _RUNTIME

    if _RUNTIME is None:
        return
    model = _RUNTIME.model
    _RUNTIME = None
    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "empty_cache"):
            mps.empty_cache()
    except Exception:
        LOGGER.debug("Không thể dọn accelerator cache", exc_info=True)


def _ensure_runtime(spec: ModelSpec) -> tuple[LoadedRuntime, float]:
    global _RUNTIME

    if _RUNTIME is not None and _RUNTIME.spec.model_id == spec.model_id:
        return _RUNTIME, 0.0
    _release_runtime()
    started = time.perf_counter()
    _RUNTIME = _load_runtime(spec)
    return _RUNTIME, (time.perf_counter() - started) * 1_000


def _runtime_input_device(runtime: LoadedRuntime) -> Any:
    try:
        return next(runtime.model.parameters()).device
    except StopIteration:
        return runtime.device


def _move_batch(batch: Any, device: Any) -> dict[str, Any]:
    if hasattr(batch, "to"):
        batch = batch.to(device)
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in dict(batch).items()
    }


def _prepare_inputs(
    runtime: LoadedRuntime,
    prompt: PromptBundle,
) -> tuple[dict[str, Any], int]:
    processor = runtime.tokenizer_or_processor

    if runtime.spec.prompt_style == "gemma":
        messages = [
            {
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
            }
            for message in prompt.messages
        ]
        batch = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    else:
        rendered = prompt.raw_prompt
        if prompt.messages and getattr(processor, "chat_template", None):
            try:
                rendered = processor.apply_chat_template(
                    list(prompt.messages),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except (ValueError, TypeError):
                LOGGER.warning(
                    "Chat template của %s không nhận messages; dùng raw fallback",
                    runtime.spec.model_id,
                )
        batch = processor(rendered, return_tensors="pt", truncation=False)

    input_tokens = int(batch["input_ids"].shape[-1])
    if input_tokens > SETTINGS.max_input_tokens:
        raise ValueError(
            f"Prompt có {input_tokens} tokens, vượt APP_MAX_INPUT_TOKENS="
            f"{SETTINGS.max_input_tokens}; hãy giảm max_context_chars."
        )
    return _move_batch(batch, _runtime_input_device(runtime)), input_tokens


def _clean_answer(answer: str) -> str:
    answer = answer.strip()
    answer = re.sub(r"(?im)^\s*(assistant|model|trợ lý)\s*:\s*", "", answer)
    answer = re.split(
        r"\n(?:CONTEXT|CÂU HỎI|QUESTION|### Hướng dẫn|### Dữ liệu truy xuất):",
        answer,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return answer.strip(" \n:-")


def generate_answer(
    spec: ModelSpec,
    prompt: PromptBundle,
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    import torch

    runtime, load_ms = _ensure_runtime(spec)
    inputs, input_tokens = _prepare_inputs(runtime, prompt)
    tokenizer_or_processor = runtime.tokenizer_or_processor
    input_length = int(inputs["input_ids"].shape[-1])

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "repetition_penalty": 1.05,
    }
    tokenizer = getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None) or eos_token_id
    if eos_token_id is not None:
        generation_kwargs["eos_token_id"] = eos_token_id
    if pad_token_id is not None:
        generation_kwargs["pad_token_id"] = pad_token_id

    started = time.perf_counter()
    with torch.inference_mode():
        outputs = runtime.model.generate(**inputs, **generation_kwargs)
    generation_ms = (time.perf_counter() - started) * 1_000
    generated_ids = outputs[0][input_length:]
    answer = tokenizer_or_processor.decode(generated_ids, skip_special_tokens=True)
    answer = _clean_answer(answer) or NO_ANSWER_MESSAGE

    return {
        "model_id": spec.model_id,
        "label": spec.label,
        "status": "ok",
        "answer": answer,
        "prompt_strategy": prompt.strategy,
        "input_tokens": input_tokens,
        "output_tokens": int(generated_ids.shape[-1]),
        "load_ms": round(load_ms, 2),
        "model_cache_hit": load_ms == 0.0,
        "generation_ms": round(generation_ms, 2),
        "warning": spec.warning,
    }


def answer_question(payload: Mapping[str, Any]) -> dict[str, Any]:
    request_started = time.perf_counter()
    request = AskRequest.parse(payload)
    retrieval = retrieve(request)
    context_started = time.perf_counter()
    context, evidences = build_context(
        retrieval.hits,
        max_chars=request.max_context_chars,
    )
    context_ms = (time.perf_counter() - context_started) * 1_000
    spec = MODEL_SPECS[request.model_id]

    if not context:
        return {
            "question": request.question,
            "retrieval": _retrieval_metadata(
                request, retrieval, evidences, context_ms=context_ms
            ),
            "context": "",
            "answer": {
                "model_id": request.model_id,
                "label": spec.label,
                "status": "skipped",
                "answer": NO_ANSWER_MESSAGE,
                "prompt_strategy": None,
                "warning": spec.warning,
            },
            "total_ms": round((time.perf_counter() - request_started) * 1_000, 2),
        }

    prompt = build_prompt(request.model_id, request.question, context)
    # Chỉ một request được thao tác model resident tại một thời điểm. Nếu model
    # không đổi thì _ensure_runtime tái sử dụng model đang nằm trong RAM/VRAM.
    with _INFERENCE_LOCK:
        try:
            answer = generate_answer(
                spec,
                prompt,
                max_new_tokens=request.max_new_tokens,
            )
        except Exception as exc:
            LOGGER.error("Model %s failed: %s", request.model_id, exc, exc_info=True)
            answer = {
                "model_id": request.model_id,
                "label": spec.label,
                "status": "error",
                "answer": "",
                "error": f"{type(exc).__name__}: {exc}",
                "prompt_strategy": prompt.strategy,
                "warning": spec.warning,
            }

    return {
        "question": request.question,
        "retrieval": _retrieval_metadata(
            request, retrieval, evidences, context_ms=context_ms
        ),
        "context": context,
        "answer": answer,
        "total_ms": round((time.perf_counter() - request_started) * 1_000, 2),
    }


def _retrieval_metadata(
    request: AskRequest,
    retrieval: RetrievalResult,
    evidences: Sequence[Mapping[str, Any]],
    *,
    context_ms: float,
) -> dict[str, Any]:
    return {
        "chunk_method": request.chunk_method,
        "collection": retrieval.collection,
        "embedding_model": SETTINGS.embedding_model,
        "knowledge_graph_enabled": request.use_knowledge_graph,
        "graph_route": retrieval.graph.route,
        "detected_person": retrieval.graph.person,
        "detected_event": retrieval.graph.event_type,
        "graph_document_count": len(retrieval.graph.document_ids),
        "hit_count": len(retrieval.hits),
        "context_evidence_count": len(evidences),
        "retrieval_ms": round(retrieval.elapsed_ms, 2),
        "graph_ms": round(retrieval.graph_ms, 2),
        "embedding_ms": round(retrieval.embedding_ms, 2),
        "embedding_cache_hit": retrieval.embedding_cache_hit,
        "qdrant_ms": round(retrieval.qdrant_ms, 2),
        "context_ms": round(context_ms, 2),
        "evidences": list(evidences),
    }


def public_config() -> dict[str, Any]:
    return {
        "chunk_methods": [
            {
                "id": method,
                "label": method.upper(),
                "collection": collection_name(method),
            }
            for method in CHUNK_METHODS
        ],
        "models": [asdict(spec) for spec in MODEL_SPECS.values()],
        "defaults": {
            "chunk_method": "fixed",
            "model_id": "phamhai/Llama-3.2-3B-Instruct-Frog",
            "use_knowledge_graph": False,
            "top_k": SETTINGS.default_top_k,
            "max_context_chars": SETTINGS.default_max_context_chars,
            "max_new_tokens": SETTINGS.default_max_new_tokens,
        },
        "runtime": {
            "device": detect_device(),
            "embedding_model": SETTINGS.embedding_model,
            "llm_model_cache_dir": str(SETTINGS.llm_model_cache_dir),
            "qdrant_url": SETTINGS.qdrant_url,
            "neo4j_configured": bool(SETTINGS.neo4j_password),
            "embedding_preload": SETTINGS.preload_embedding,
            "qdrant_preload": SETTINGS.preload_qdrant_client,
            "embedding_local_files_only": SETTINGS.embedding_local_files_only,
            "query_cache_size": SETTINGS.query_embedding_cache_size,
        },
    }


HTML_PAGE = r"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Hybrid RAG Benchmark</title>
  <style>
    :root{color-scheme:light;--bg:#f3f6f8;--panel:#fff;--ink:#17212b;--muted:#607080;
      --line:#d9e0e7;--accent:#075985;--accent2:#0e7490;--bad:#b42318;--ok:#067647}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
      font:14px/1.5 Inter,Segoe UI,Arial,sans-serif}.wrap{width:min(1440px,calc(100% - 32px));margin:auto}
    header{background:#082f49;color:white;padding:18px 0}h1{font-size:22px;margin:0}.sub{opacity:.8;margin-top:3px}
    main{padding:20px 0 42px}.grid{display:grid;grid-template-columns:360px 1fr;gap:18px;align-items:start}
    .panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;
      box-shadow:0 5px 18px #0f172a0d}.controls{position:sticky;top:14px}h2,h3{margin:0 0 12px}
    label.title{display:block;font-weight:700;margin:14px 0 7px}select,textarea,input[type=number]{width:100%;
      border:1px solid var(--line);border-radius:7px;padding:9px;background:white;color:var(--ink)}textarea{min-height:115px;resize:vertical}
    .muted{color:var(--muted)}.warning{color:#9a6700;font-size:12px}.row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
    .switch{display:flex;gap:9px;align-items:center;margin:14px 0}.collection{padding:8px;border-radius:6px;background:#eef6fa;
      color:var(--accent);overflow-wrap:anywhere;font-family:Consolas,monospace;font-size:12px}
    button{width:100%;border:0;border-radius:7px;padding:11px;background:var(--accent);color:white;font-weight:700;cursor:pointer}
    button:hover{background:var(--accent2)}button:disabled{opacity:.55;cursor:wait}.status{min-height:22px;margin-top:9px;color:var(--muted)}
    .summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin-bottom:14px}
    .metric{padding:10px;border:1px solid var(--line);border-radius:7px}.metric b{display:block;font-size:16px;overflow-wrap:anywhere}
    .answer{border:1px solid var(--line);border-radius:8px;padding:14px}
    .answer.ok{border-top:4px solid var(--ok)}.answer.error{border-top:4px solid var(--bad)}.answer pre,.context{white-space:pre-wrap;
      overflow-wrap:anywhere;font:14px/1.55 Inter,Segoe UI,Arial,sans-serif}.meta{font-size:12px;color:var(--muted);margin:8px 0}
    details{margin-top:14px;border:1px solid var(--line);border-radius:8px;padding:10px}summary{cursor:pointer;font-weight:700}
    .error-text{color:var(--bad);white-space:pre-wrap}.hidden{display:none}@media(max-width:850px){.grid{grid-template-columns:1fr}.controls{position:static}}
  </style>
</head>
<body>
<header><div class="wrap"><h1>Hybrid RAG Benchmark</h1><div class="sub">Một Chunking Method × một Generation Model · Qdrant + Knowledge Graph tùy chọn</div></div></header>
<main class="wrap"><div class="grid">
  <form id="form" class="panel controls">
    <h2>Cấu hình thử nghiệm</h2>
    <label class="title" for="chunk">Phương pháp chunking</label><select id="chunk"></select>
    <div id="collection" class="collection"></div>
    <label class="title" for="model">Model sinh câu trả lời</label><select id="model"></select>
    <div id="model-note" class="warning"></div>
    <label class="switch"><input id="kg" type="checkbox"> Bật truy vấn Knowledge Graph</label>
    <div id="kg-note" class="warning"></div>
    <div class="row">
      <div><label class="title" for="top-k">Top K</label><input id="top-k" type="number" min="1" max="50"></div>
      <div><label class="title" for="new-tokens">Output tokens</label><input id="new-tokens" type="number" min="32" max="4096"></div>
    </div>
    <label class="title" for="context-chars">Context characters</label><input id="context-chars" type="number" min="1000" max="100000" step="500">
    <label class="title" for="question">Câu hỏi</label><textarea id="question" required placeholder="Nhập câu hỏi kiểm thử..."></textarea>
    <button id="submit" type="submit">Retrieve và sinh câu trả lời</button><div id="status" class="status"></div>
  </form>
  <section class="panel"><h2>Kết quả</h2><div id="empty" class="muted">Chưa chạy thử nghiệm.</div>
    <div id="result" class="hidden"><div id="summary" class="summary"></div><div id="answer"></div>
      <details><summary>Context và evidence đã cấp cho model</summary><pre id="context" class="context"></pre></details>
    </div><div id="fatal" class="error-text"></div>
  </section>
</div></main>
<script>
const el=id=>document.getElementById(id);let config;
function metric(label,value){const d=document.createElement('div');d.className='metric';const s=document.createElement('span');s.textContent=label;
  const b=document.createElement('b');b.textContent=value??'N/A';d.append(s,b);return d}
function updateCollection(){const m=config.chunk_methods.find(x=>x.id===el('chunk').value);el('collection').textContent=m?m.collection:''}
function updateModelNote(){const m=config.models.find(x=>x.model_id===el('model').value);el('model-note').textContent=m?.warning||''}
async function init(){const response=await fetch('/api/config');config=await response.json();
  for(const m of config.chunk_methods){const o=document.createElement('option');o.value=m.id;o.textContent=m.label;el('chunk').append(o)}
  el('chunk').value=config.defaults.chunk_method;el('chunk').addEventListener('change',updateCollection);updateCollection();
  for(const m of config.models){const o=document.createElement('option');o.value=m.model_id;o.textContent=`${m.label} · ${m.group}`;el('model').append(o)}
  el('model').value=config.defaults.model_id;el('model').addEventListener('change',updateModelNote);updateModelNote();
  el('kg').checked=config.defaults.use_knowledge_graph;el('top-k').value=config.defaults.top_k;el('context-chars').value=config.defaults.max_context_chars;
  el('new-tokens').value=config.defaults.max_new_tokens;if(!config.runtime.neo4j_configured)el('kg-note').textContent='NEO4J_PASSWORD chưa được cấu hình.';
}
function render(data){const r=data.retrieval;el('empty').classList.add('hidden');el('result').classList.remove('hidden');el('fatal').textContent='';
  const summary=el('summary');summary.replaceChildren(metric('Chunking',r.chunk_method.toUpperCase()),metric('Hits / Evidence',`${r.hit_count} / ${r.context_evidence_count}`),
    metric('KG',`${r.graph_ms} ms · ${r.graph_route}`),metric('Embedding',`${r.embedding_ms} ms${r.embedding_cache_hit?' · cache':''}`),
    metric('Qdrant',`${r.qdrant_ms} ms`),metric('Context',`${r.context_ms} ms`),metric('Toàn request',`${data.total_ms} ms`),metric('Collection',r.collection));
  const answer=el('answer');answer.replaceChildren();const a=data.answer;const card=document.createElement('article');card.className=`answer ${a.status==='ok'?'ok':'error'}`;
    const h=document.createElement('h3');h.textContent=a.label;const id=document.createElement('div');id.className='muted';id.textContent=a.model_id;const meta=document.createElement('div');meta.className='meta';
    meta.textContent=a.status==='ok'?`${a.prompt_strategy} · input ${a.input_tokens} · output ${a.output_tokens} · ${a.model_cache_hit?'model cache hit':`load ${a.load_ms} ms`} · generate ${a.generation_ms} ms`:a.prompt_strategy||'';
    const body=document.createElement('pre');body.textContent=a.status==='ok'?a.answer:(a.error||a.answer||'Model bị bỏ qua');if(a.status!=='ok')body.className='error-text';
    card.append(h,id,meta,body);if(a.warning){const w=document.createElement('div');w.className='warning';w.textContent=a.warning;card.append(w)}answer.append(card);
  el('context').textContent=data.context||'Không có context.'}
el('form').addEventListener('submit',async event=>{event.preventDefault();el('submit').disabled=true;el('status').textContent='Đang retrieve và sinh câu trả lời...';el('fatal').textContent='';
  try{const response=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:el('question').value,
    chunk_method:el('chunk').value,model_id:el('model').value,use_knowledge_graph:el('kg').checked,top_k:Number(el('top-k').value),
    max_context_chars:Number(el('context-chars').value),max_new_tokens:Number(el('new-tokens').value)})});const data=await response.json();
    if(!response.ok)throw new Error(data.error||'Request thất bại');render(data);el('status').textContent='Hoàn tất.'}
  catch(error){el('fatal').textContent=error.message;el('status').textContent='Có lỗi.'}finally{el('submit').disabled=false}});
init().catch(error=>{el('fatal').textContent=`Không tải được cấu hình: ${error.message}`});
</script></body></html>"""


class DemoRequestHandler(BaseHTTPRequestHandler):
    server_version = "HybridRAGDemo/1.0"
    max_request_bytes = 64 * 1024

    def do_GET(self) -> None:  # noqa: N802 - API của BaseHTTPRequestHandler
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send_text(HTML_PAGE, "text/html; charset=utf-8")
        elif path == "/api/config":
            self._send_json(public_config())
        elif path == "/health":
            self._send_json(
                {
                    "status": "ok",
                    "device": detect_device(),
                    "resident_model": _RUNTIME.spec.model_id if _RUNTIME else None,
                }
            )
        else:
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 - API của BaseHTTPRequestHandler
        if urlparse(self.path).path != "/api/ask":
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            result = answer_question(self._read_json())
            self._send_json(result)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            LOGGER.error("Request failed: %s\n%s", exc, traceback.format_exc())
            self._send_json(
                {"error": f"{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _read_json(self) -> Mapping[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Thiếu Content-Length")
        length = int(raw_length)
        if length <= 0 or length > self.max_request_bytes:
            raise ValueError(f"Request body phải nằm trong 1..{self.max_request_bytes} bytes")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("JSON body phải là object")
        return payload

    def _send_json(
        self,
        payload: Mapping[str, Any],
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(
        self,
        content: str,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), format % args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=SETTINGS.host)
    parser.add_argument("--port", type=int, default=SETTINGS.port)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=os.getenv("APP_LOG_LEVEL", "INFO").upper(),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    # Windows PowerShell cũ có thể dùng cp1252, không in được help/log tiếng Việt.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise ValueError("--port phải nằm trong [1, 65535]")
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    if SETTINGS.preload_embedding:
        preload_started = time.perf_counter()
        try:
            get_embedder()
            LOGGER.info(
                "Embedding model preloaded in %.2f ms",
                (time.perf_counter() - preload_started) * 1_000,
            )
        except Exception as exc:
            # Vẫn mở UI để người vận hành thấy lỗi cụ thể khi gửi request và có
            # thể sửa HF cache/network mà không làm mất trang cấu hình.
            LOGGER.warning("Embedding preload failed: %s", exc)
    if SETTINGS.preload_qdrant_client:
        qdrant_started = time.perf_counter()
        try:
            get_qdrant_client()
            LOGGER.info(
                "Qdrant client preloaded in %.2f ms",
                (time.perf_counter() - qdrant_started) * 1_000,
            )
        except Exception as exc:
            LOGGER.warning("Qdrant client preload failed: %s", exc)
    server = ThreadingHTTPServer((args.host, args.port), DemoRequestHandler)
    LOGGER.info("Hybrid RAG demo: http://%s:%s", args.host, args.port)
    LOGGER.info("LLM model cache: %s", SETTINGS.llm_model_cache_dir)
    LOGGER.info(
        "Collections: %s",
        ", ".join(f"{method}={collection_name(method)}" for method in CHUNK_METHODS),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping server")
    finally:
        server.server_close()
        KG_RETRIEVER.close()
        with _INFERENCE_LOCK:
            _release_runtime()


if __name__ == "__main__":
    main()
