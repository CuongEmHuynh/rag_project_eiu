"""BM25 + Reciprocal Rank Fusion (RRF) cho truy xuất lai: vector (Qdrant) + từ vựng (BM25).

Module chỉ phụ thuộc thư viện chuẩn và (tùy chọn) qdrant_client; không import neo4j/torch nên test độc lập được.

Luồng của `fused_search`:
  1. Dense: Qdrant tìm top-N chunk gần vector câu hỏi.
  2. BM25: chỉ mục từ vựng dựng trong bộ nhớ từ chính các chunk trong Qdrant (scroll một lần, có cache),
     chấm điểm top-N chunk theo từ khóa (bỏ dấu, không phân biệt hoa thường).
  3. RRF: điểm của chunk = tổng w / (k + hạng) qua các danh sách; chỉ dùng THỨ HẠNG nên không cần chuẩn hóa
     điểm cosine với điểm BM25 (hai thang điểm khác nhau).
  4. (tùy chọn) giới hạn số chunk mỗi văn bản để top-k không bị một văn bản nhiều chunk chiếm hết.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

# Khóa payload chấp nhận cho ba schema đang có trong dự án:
#   v1 (chunk_text, doc_id) | chunking v2 (retrieval_text, document_id, Id) | method_chunking "rag_payload_v1"
#   (text, document_id = KeyFileId, source_row_id = Id của CSV, document_summary, document_no).
TEXT_KEYS = ("retrieval_text", "chunk_text", "text", "normalized_text", "raw_text")
DOC_KEYS = ("document_id", "doc_id")                              # định danh văn bản dùng để giới hạn chunk/văn bản
ID_KEYS = ("document_id", "doc_id", "source_row_id", "Id")        # mọi khóa có thể khớp id từ graph (Document.id = Id của CSV)
SUMMARY_KEYS = ("document_summary", "Summary", "summary")
NO_KEYS = ("document_no", "No", "doc_no")


def fold(text: str) -> str:
    """Bỏ dấu tiếng Việt, hạ chữ thường, gộp khoảng trắng (chịu được lỗi dấu của OCR)."""
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D").lower()
    return re.sub(r"\s+", " ", s).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", fold(text)) if len(t) > 1]


class BM25Index:
    """BM25 Okapi với chỉ mục ngược. ids[i] là định danh của văn bản thứ i."""

    def __init__(self, ids: Sequence[Any], texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        if len(ids) != len(texts):
            raise ValueError("ids và texts phải cùng độ dài")
        self.ids = list(ids)
        self.k1, self.b = k1, b
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, text in enumerate(texts):
            tf = Counter(tokenize(text))
            self.doc_len.append(sum(tf.values()))
            for term, f in tf.items():
                self.postings[term].append((i, f))
        n = len(self.ids)
        self.avg_len = (sum(self.doc_len) / n) if n else 0.0
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query: str, top_n: int = 50) -> list[tuple[Any, float]]:
        """Trả về [(id, điểm)] giảm dần, chỉ gồm văn bản có điểm > 0. Ổn định theo thứ tự nạp khi bằng điểm."""
        scores: dict[int, float] = defaultdict(float)
        # sorted(): thứ tự lặp của set thay đổi theo từng tiến trình (băm chuỗi ngẫu nhiên hóa), làm thứ tự cộng số thực khác nhau
        # và đảo thứ hạng các chunk điểm sát nhau giữa các lần chạy. Duyệt theo thứ tự cố định để kết quả tái lập được.
        for term in sorted(set(tokenize(query))):
            for i, f in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.doc_len[i] / self.avg_len if self.avg_len else 1.0
                scores[i] += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        return [(self.ids[i], s) for i, s in ranked if s > 0]


def reciprocal_rank_fusion(
    rank_lists: Sequence[Sequence[Any]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[Any, float]]:
    """RRF: điểm(d) = Σ_i w_i / (k + hạng_i(d)), hạng tính từ 1. Trả về [(id, điểm)] giảm dần.

    Phần tử bằng điểm được xếp theo lần xuất hiện đầu tiên (danh sách đứng trước ưu tiên) để kết quả xác định.
    """
    weights = list(weights) if weights is not None else [1.0] * len(rank_lists)
    if len(weights) != len(rank_lists):
        raise ValueError("weights phải cùng độ dài với rank_lists")
    score: dict[Any, float] = defaultdict(float)
    first_seen: dict[Any, int] = {}
    for w, lst in zip(weights, rank_lists):
        for rank, item in enumerate(lst, start=1):
            score[item] += w / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(score.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def cap_per_group(ranked: Iterable[Any], group_of: Callable[[Any], Any], max_per_group: int | None) -> list[Any]:
    """Giữ thứ tự, bỏ phần tử vượt quá max_per_group trong cùng một nhóm. None/<=0 nghĩa là không giới hạn."""
    if not max_per_group or max_per_group <= 0:
        return list(ranked)
    count: Counter = Counter()
    out = []
    for item in ranked:
        g = group_of(item)
        if count[g] < max_per_group:
            count[g] += 1
            out.append(item)
    return out


# ----------------------------------------------------------------------------- tích hợp Qdrant

def _first(payload: dict, keys: Sequence[str]) -> Any:
    for key in keys:
        val = payload.get(key)
        if val not in (None, ""):
            return val
    return None


def doc_of(payload: dict) -> str:
    """Định danh văn bản của một chunk (document_id của schema v2/rag_payload_v1 hoặc doc_id của v1)."""
    return str(_first(payload, DOC_KEYS) or "")


def doc_ids_of(payload: dict) -> set[str]:
    """Mọi định danh (chữ thường) mà một chunk có thể khớp với id từ graph."""
    return {str(payload[k]).casefold() for k in ID_KEYS if payload.get(k) not in (None, "")}


def lexical_text(payload: dict) -> str:
    """Văn bản đưa vào chỉ mục BM25 của một chunk.

    - retrieval_text (chunking v2) đã có sẵn tiền tố "Văn bản/Số/Phần", dùng nguyên.
    - Các schema còn lại (vd. rag_payload_v1) chỉ lưu `text` thuần; tên sinh viên, MSSV và số hiệu nằm ở
      document_summary / document_no, nên ghép chúng vào để BM25 tìm được. (Vector của các chunk đó được embed từ
      `text` thuần, nên đây là phần bù duy nhất cho truy vấn theo tên/số hiệu.)
    """
    if payload.get("retrieval_text"):
        return str(payload["retrieval_text"])
    parts = [_first(payload, SUMMARY_KEYS), _first(payload, NO_KEYS), payload.get("section_title"), _first(payload, TEXT_KEYS)]
    return "\n".join(str(p) for p in parts if p)


def normalize_payload(payload: dict) -> dict:
    """Bổ sung khóa tương thích schema v1 để `build_context*` cũ vẫn đọc được payload v2/rag_payload_v1. Không ghi đè khóa có sẵn."""
    p = dict(payload or {})
    p.setdefault("chunk_text", _first(p, TEXT_KEYS) or "")
    p.setdefault("doc_id", doc_of(p))
    aliases = (("doc_no", ("No", "document_no")), ("date", ("DateDocument", "document_date")),
               ("summary", ("Summary", "document_summary")), ("file_url", ("FilePathMinio",)))
    for new, olds in aliases:
        if p.get(new) in (None, ""):
            val = _first(p, olds)
            if val is not None:
                p[new] = val
    storage = p.get("storage")
    if p.get("file_url") in (None, "") and isinstance(storage, dict) and storage.get("object_key"):
        p["file_url"] = storage["object_key"]
    return p


@dataclass
class Hit:
    """Tương thích ScoredPoint ở các chỗ pipeline dùng: .id, .score, .payload.

    score là điểm RRF đã chia cho giá trị tối đa có thể (rank 1 ở mọi danh sách = 1,0) để nằm trong [0, 1].
    LƯU Ý: thang điểm này KHÁC điểm cosine; ngưỡng `min_score` của `select_evidence` không còn mang ý nghĩa cũ.
    """
    id: Any
    score: float
    payload: dict
    fused_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    boosted: bool = False          # chunk thuộc văn bản mà graph nhắc tới


@dataclass
class LexicalIndex:
    bm25: BM25Index
    payloads: dict[Any, dict] = field(default_factory=dict)


_INDEX_CACHE: dict[str, LexicalIndex] = {}


def build_lexical_index(qdrant, collection: str, batch: int = 256) -> LexicalIndex:
    """Scroll toàn bộ collection (chỉ payload) và dựng BM25 trong bộ nhớ. Bỏ qua bản ghi record_type == 'parent'."""
    ids, texts, payloads = [], [], {}
    offset = None
    while True:
        points, offset = qdrant.scroll(collection_name=collection, limit=batch, offset=offset,
                                       with_payload=True, with_vectors=False)
        for p in points:
            payload = p.payload or {}
            if payload.get("record_type") == "parent":
                continue
            text = lexical_text(payload)
            if not text:
                continue
            ids.append(p.id)
            texts.append(text)
            payloads[p.id] = payload
        if offset is None:
            break
    return LexicalIndex(BM25Index(ids, texts), payloads)


def get_lexical_index(qdrant, collection: str, refresh: bool = False) -> LexicalIndex:
    """Lấy chỉ mục từ cache theo tên collection. Gọi với refresh=True sau khi nạp thêm dữ liệu vào Qdrant."""
    if refresh or collection not in _INDEX_CACHE:
        _INDEX_CACHE[collection] = build_lexical_index(qdrant, collection)
    return _INDEX_CACHE[collection]


def fused_search(
    qdrant,
    collection: str,
    query_vector: Sequence[float],
    query_text: str,
    top_k: int = 5,
    n_candidates: int = 50,
    rrf_k: int = 60,
    weights: Sequence[float] = (1.0, 1.0),
    max_per_doc: int | None = 3,
    allowed_doc_ids: Sequence[str] | None = None,
    boost_lists: Sequence[tuple[Sequence[str], float]] = (),
) -> list[Hit]:
    """Truy xuất lai dense + BM25 (+ các danh sách graph) hợp nhất bằng RRF, trả về tối đa top_k Hit.

    allowed_doc_ids (tùy chọn): LỌC CỨNG, chỉ giữ chunk của các văn bản này (so khớp không phân biệt hoa thường), áp cho cả hai nguồn.
    boost_lists (tùy chọn): [(danh sách id văn bản, trọng số)]: CỘNG ĐIỂM, không loại ai. Mỗi danh sách trở thành một xếp hạng
        dense bị giới hạn trong các văn bản đó, rồi tham gia RRF cùng dense và BM25 trên toàn kho; chunk của văn bản được graph
        nhắc tới vì thế xuất hiện thêm ở một danh sách nữa và được đẩy lên, trong khi chunk ngoài graph vẫn còn cơ hội.
    max_per_doc: số chunk tối đa mỗi văn bản trong kết quả cuối (mặc định 3, theo `max_children_per_parent` của spec v3).
    """
    allowed = {str(a).casefold() for a in allowed_doc_ids} if allowed_doc_ids else None
    qfilter = _id_filter(allowed_doc_ids) if allowed_doc_ids else None

    dense_points = qdrant.query_points(collection_name=collection, query=list(query_vector), query_filter=qfilter,
                                       limit=n_candidates, with_payload=True).points
    payloads: dict[Any, dict] = {p.id: (p.payload or {}) for p in dense_points}
    dense_ids = [p.id for p in dense_points]

    boost_ids: list[list[Any]] = []
    boost_weights: list[float] = []
    for doc_ids, weight in boost_lists:
        if not doc_ids:
            continue
        pts = qdrant.query_points(collection_name=collection, query=list(query_vector), query_filter=_id_filter(doc_ids),
                                  limit=n_candidates, with_payload=True).points
        for p in pts:
            payloads.setdefault(p.id, p.payload or {})
        boost_ids.append([p.id for p in pts])
        boost_weights.append(float(weight))

    index = get_lexical_index(qdrant, collection)
    bm25_hits = index.bm25.search(query_text, top_n=n_candidates * 4 if allowed else n_candidates)
    if allowed:
        bm25_hits = [(i, s) for i, s in bm25_hits if doc_ids_of(index.payloads[i]) & allowed][:n_candidates]
    bm25_ids = [i for i, _ in bm25_hits]
    for i in bm25_ids:
        payloads.setdefault(i, index.payloads[i])

    fused = reciprocal_rank_fusion([dense_ids, bm25_ids, *boost_ids], k=rrf_k, weights=[*weights, *boost_weights])
    ordered = cap_per_group([pid for pid, _ in fused], lambda pid: doc_of(payloads[pid]), max_per_doc)[:top_k]

    fused_score = dict(fused)
    max_possible = (sum(weights) + sum(boost_weights)) / (rrf_k + 1)
    dense_rank = {pid: r for r, pid in enumerate(dense_ids, 1)}
    bm25_rank = {pid: r for r, pid in enumerate(bm25_ids, 1)}
    boosted = {pid for lst in boost_ids for pid in lst}
    return [Hit(id=pid, score=fused_score[pid] / max_possible, payload=normalize_payload(payloads[pid]),
                fused_score=fused_score[pid], dense_rank=dense_rank.get(pid), bm25_rank=bm25_rank.get(pid),
                boosted=pid in boosted)
            for pid in ordered]


def _id_filter(doc_ids: Sequence[str]):
    """Filter Qdrant khớp văn bản theo bất kỳ khóa id nào, không phân biệt hoa/thường."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny
    ids = list(doc_ids)
    ids = list(dict.fromkeys(ids + [i.lower() for i in ids] + [i.upper() for i in ids]))
    # Id từ graph (= cột Id của CSV) nằm ở `Id` (chunking v2), `source_row_id` (rag_payload_v1) hoặc `document_id`/`doc_id`
    # tùy schema; chữ hoa/thường cũng có thể khác nhau giữa các nguồn. Khớp bất kỳ khóa nào.
    return Filter(should=[FieldCondition(key=k, match=MatchAny(any=ids)) for k in ID_KEYS])
