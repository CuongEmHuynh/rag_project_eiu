"""Graph cộng điểm cho truy xuất lai: tìm "hạt giống" thực thể trong câu hỏi, đổi thành danh sách văn bản để RRF.

Khác bộ lọc cứng cũ: graph KHÔNG loại tài liệu nào. Nó chỉ cho biết văn bản nào được nhắc tới (qua MSSV, số hiệu,
tên người, hoặc loại quyết định), và `lexical_fusion.fused_search` cộng thêm điểm cho các chunk của những văn bản đó.

Danh mục thực thể (Person, Document) được nạp một lần từ Neo4j (chỉ đọc) và cache; việc khớp thực hiện trong Python bằng
so khớp KHÔNG DẤU, không phân biệt hoa thường. Với kho rất lớn nên chuyển việc khớp sang Cypher có chỉ mục.
Nếu Neo4j lỗi, `graph_boost_lists` trả về [] (rơi về BM25 + dense) và ghi cảnh báo, không ném lỗi.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

LOGGER = logging.getLogger("graph_boost")

NAME_TOKEN_OVERLAP = 0.75      # tỷ lệ token của tên phải xuất hiện trong câu hỏi (khi không khớp nguyên tên)
MIN_NAME_TOKENS = 2
HINT_WEIGHT = 0.5              # trọng số danh sách "cùng loại quyết định" (tín hiệu mềm), giá trị đặt trước, không chỉnh theo dữ liệu đánh giá
ENTITY_WEIGHT = 1.0

CATALOG_PERSONS = """
MATCH (p:Person)
OPTIONAL MATCH (d:Document)-[:MENTIONS]->(p)
RETURN p.id AS id, p.name AS name, p.mssv AS mssv, p.mssv_new AS mssv_new, collect(DISTINCT d.id) AS docs
"""
CATALOG_DOCS = "MATCH (d:Document) RETURN d.id AS id, d.no AS no, d.kind AS kind"


def fold(text: str) -> str:
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D").lower()
    return re.sub(r"\s+", " ", s).strip()


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", fold(text)) if len(t) > 1]


@dataclass
class Catalog:
    persons: list[dict] = field(default_factory=list)   # id, name, mssv, mssv_new, docs
    docs: list[dict] = field(default_factory=list)      # id, no, kind


@dataclass
class Seeds:
    entity_docs: list[str] = field(default_factory=list)     # văn bản được nhắc trực tiếp (MSSV, số hiệu, tên)
    hint_docs: list[str] = field(default_factory=list)       # văn bản cùng loại quyết định với câu hỏi (tín hiệu mềm)
    matched: dict = field(default_factory=dict)              # để ghi log/kiểm tra


def find_seeds(question: str, catalog: Catalog) -> Seeds:
    fq = fold(question)
    compact = fq.replace(" ", "")
    qtok = set(_tokens(question))
    entity: dict[str, str] = {}

    for n in re.findall(r"(?<!\d)\d{10}(?!\d)", question):                       # MSSV
        for p in catalog.persons:
            if n in (p.get("mssv"), p.get("mssv_new")):
                for d in p["docs"]:
                    entity.setdefault(d, f"mssv:{n}")
    for d in catalog.docs:                                                       # số hiệu văn bản
        no = fold(d.get("no") or "").replace(" ", "")
        if not no:
            continue
        core = re.sub(r"/\d{4}$", "", no)                                        # bỏ năm cuối để chịu câu hỏi viết tắt
        if no in compact or (len(core) >= 8 and core in compact):
            entity.setdefault(d["id"], f"no:{d['no']}")
    for p in catalog.persons:                                                    # tên người
        name = fold(p.get("name") or "")
        toks = _tokens(p.get("name") or "")
        if not toks:
            continue
        full = name in fq
        part = len(toks) >= MIN_NAME_TOKENS and sum(t in qtok for t in toks) / len(toks) >= NAME_TOKEN_OVERLAP
        if full or part:
            for d in p["docs"]:
                entity.setdefault(d, f"name:{p['name']}")

    kind = None
    if re.search(r"rut mon|diem w\b|nhan diem w", fq):
        kind = "rut_mon_W"
    elif "chuyen diem" in fq:
        kind = "chuyen_diem"
    hints = sorted(d["id"] for d in catalog.docs if kind and d.get("kind") == kind and d["id"] not in entity)
    return Seeds(entity_docs=sorted(entity), hint_docs=hints, matched={"entity": entity, "kind": kind})


_CATALOG_CACHE: dict[int, Catalog] = {}


def load_catalog(driver) -> Catalog:
    from neo4j import READ_ACCESS
    with driver.session(default_access_mode=READ_ACCESS) as s:
        persons = [dict(r) for r in s.run(CATALOG_PERSONS)]
        docs = [dict(r) for r in s.run(CATALOG_DOCS)]
    return Catalog(persons=persons, docs=docs)


def get_catalog(driver, refresh: bool = False) -> Catalog:
    """Cache theo đối tượng driver. Gọi refresh=True sau khi nạp thêm dữ liệu vào Neo4j."""
    key = id(driver)
    if refresh or key not in _CATALOG_CACHE:
        _CATALOG_CACHE[key] = load_catalog(driver)
    return _CATALOG_CACHE[key]


def graph_boost_lists(driver, question: str, entity_weight: float = ENTITY_WEIGHT, hint_weight: float = HINT_WEIGHT,
                      use_hint: bool = True) -> list[tuple[list[str], float]]:
    """[(danh sách id văn bản, trọng số RRF)] cho fused_search(boost_lists=...). Không bao giờ ném lỗi."""
    try:
        seeds = find_seeds(question, get_catalog(driver))
    except Exception as exc:                                    # Neo4j tắt, sai mật khẩu, schema khác...
        LOGGER.warning("Graph boost bị bỏ qua (%s: %s); dùng dense + BM25.", type(exc).__name__, exc)
        return []
    out: list[tuple[list[str], float]] = []
    if seeds.entity_docs:
        out.append((seeds.entity_docs, entity_weight))
    if use_hint and seeds.hint_docs:
        out.append((seeds.hint_docs, hint_weight))
    return out
