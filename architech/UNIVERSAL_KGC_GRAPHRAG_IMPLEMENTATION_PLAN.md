# UNIVERSAL KGC / GRAPHRAG IMPLEMENTATION PLAN
## Universal, Provenance-Aware Knowledge Graph Construction for Noisy Vietnamese Administrative Documents

**Mục tiêu:** Xây dựng pipeline tổng quát cho nhiều loại văn bản scan/OCR (Quyết định, Công văn, Tờ trình, Hợp đồng, Quy chế, Thông báo, Phụ lục, Biên bản...), trích xuất Entity / Event / Assertion, canonicalization, entity resolution, global fusion, lưu Neo4j + Qdrant, và phục vụ Hybrid GraphRAG.

---

# 0. Nguyên tắc kiến trúc

Không xây pipeline theo kiểu:

```python
if document_type == "QUYET_DINH":
    ...
elif document_type == "HOP_DONG":
    ...
```

Thay vào đó:

```text
Raw OCR + Metadata
        ↓
OCR Normalization
        ↓
Universal Structure Parsing
        ↓
Structure-aware Chunking
        ↓
Entity / Event / Assertion Extraction
        ↓
Evidence Grounding
        ↓
Bronze KG
        ↓
Entity Resolution
        ↓
Predicate / Schema Canonicalization
        ↓
Conflict Resolution + Global Fusion
        ↓
Silver KG
        ↓
Validation / Confidence / Human Review
        ↓
Gold KG
        ↓
Neo4j + Qdrant
        ↓
Hybrid GraphRAG
```

`document_type` chỉ đóng vai trò **soft context**, không quyết định logic parser/extractor.

---

# 1. Phạm vi MVP

MVP nên hỗ trợ tối thiểu:

- OCR text + metadata SQL/CSV.
- Universal structural parsing.
- Structure-aware chunking.
- Entity extraction.
- Event extraction.
- Assertion extraction.
- Evidence span/provenance.
- Entity resolution toàn corpus.
- Relation/predicate canonicalization.
- Neo4j materialization.
- Qdrant evidence retrieval.
- Hybrid Graph + Vector retrieval.
- Benchmark extraction + retrieval.

Chưa cần ngay:

- Full ontology induction tự động.
- Human annotation UI.
- Temporal reasoning phức tạp.
- Graph neural network.
- Distributed execution.

Các phần trên có thể bổ sung ở Phase 2.

---

# 2. Công nghệ đề xuất

```text
Python              3.11+
Pydantic            2.x
FastAPI             API/service layer
Typer               CLI
Polars/Pandas        tabular metadata
Qdrant               vector DB
Neo4j                property graph
PostgreSQL           metadata/job state (nếu cần)
MinIO                raw documents
Transformers         local models
sentence-transformers embeddings
vLLM / llama.cpp     local LLM serving
RapidFuzz            lexical entity matching
NetworkX             offline graph analysis/testing
PyTest               unit/integration tests
MLflow               experiments
Docker Compose       local development
```

Khuyến nghị ban đầu: pipeline Python thuần + Neo4j + Qdrant. Chỉ thêm workflow engine khi corpus lớn.

---

# 3. Cấu trúc repository

```text
universal_kgc/
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── configs/
│   ├── base.yaml
│   ├── extraction.yaml
│   ├── ontology.yaml
│   ├── predicates.yaml
│   └── evaluation.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── bronze/
│   ├── silver/
│   ├── gold/
│   └── eval/
│
├── src/
│   └── kgc/
│       ├── domain/
│       │   ├── document.py
│       │   ├── structure.py
│       │   ├── entity.py
│       │   ├── event.py
│       │   ├── assertion.py
│       │   └── provenance.py
│       │
│       ├── ingestion/
│       │   ├── metadata_reader.py
│       │   ├── ocr_reader.py
│       │   └── document_loader.py
│       │
│       ├── normalization/
│       │   ├── text_normalizer.py
│       │   └── vietnamese_rules.py
│       │
│       ├── structure/
│       │   ├── parser.py
│       │   ├── signals.py
│       │   └── hierarchy.py
│       │
│       ├── chunking/
│       │   ├── base.py
│       │   ├── structure_aware.py
│       │   └── chunk_builder.py
│       │
│       ├── extraction/
│       │   ├── base.py
│       │   ├── llm_extractor.py
│       │   ├── entity_extractor.py
│       │   ├── event_extractor.py
│       │   ├── assertion_extractor.py
│       │   └── prompts/
│       │
│       ├── grounding/
│       │   ├── evidence_matcher.py
│       │   └── span_aligner.py
│       │
│       ├── canonicalization/
│       │   ├── predicate_registry.py
│       │   ├── predicate_mapper.py
│       │   └── schema_mapper.py
│       │
│       ├── resolution/
│       │   ├── candidate_generator.py
│       │   ├── entity_matcher.py
│       │   ├── entity_resolver.py
│       │   └── alias_store.py
│       │
│       ├── fusion/
│       │   ├── graph_fusion.py
│       │   ├── conflict_resolver.py
│       │   └── confidence.py
│       │
│       ├── storage/
│       │   ├── neo4j_store.py
│       │   ├── qdrant_store.py
│       │   └── repositories.py
│       │
│       ├── retrieval/
│       │   ├── query_router.py
│       │   ├── vector_retriever.py
│       │   ├── graph_retriever.py
│       │   └── hybrid_retriever.py
│       │
│       ├── evaluation/
│       │   ├── extraction_metrics.py
│       │   ├── resolution_metrics.py
│       │   ├── retrieval_metrics.py
│       │   └── rag_metrics.py
│       │
│       ├── pipelines/
│       │   ├── bronze_pipeline.py
│       │   ├── silver_pipeline.py
│       │   ├── gold_pipeline.py
│       │   └── full_pipeline.py
│       │
│       └── cli.py
│
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/
```

---

# 4. STEP 1 — Chuẩn hóa Data Contract

## 4.1 Mục tiêu

Tạo schema chung cho tất cả stages để tránh mỗi module trả một JSON khác nhau.

## 4.2 Document model

```python
# src/kgc/domain/document.py

from pydantic import BaseModel, Field
from typing import Optional


class SourceMetadata(BaseModel):
    key_file_id: Optional[str] = None
    record_id: Optional[str] = None
    file_id_minio: Optional[str] = None
    file_name_minio: Optional[str] = None
    file_path_minio: Optional[str] = None


class Document(BaseModel):
    document_id: str

    document_no: Optional[str] = None
    document_type: Optional[str] = None
    title: Optional[str] = None
    author: Optional[str] = None
    summary: Optional[str] = None
    issued_date: Optional[str] = None

    page_start: Optional[int] = None
    page_end: Optional[int] = None

    source: SourceMetadata

    raw_text: str
    normalized_text: Optional[str] = None

    metadata_confidence: float = 1.0
```

## 4.3 StructuralUnit

```python
# src/kgc/domain/structure.py

from pydantic import BaseModel
from typing import Optional, Literal

UnitType = Literal[
    "HEADER",
    "TITLE",
    "METADATA",
    "RECITAL",
    "LEGAL_BASIS",
    "SECTION",
    "ARTICLE",
    "CLAUSE",
    "ITEM",
    "TABLE",
    "APPENDIX",
    "SIGNATURE",
    "RECIPIENT",
    "FOOTNOTE",
    "OTHER",
]


class StructuralUnit(BaseModel):
    unit_id: str
    document_id: str

    unit_type: UnitType

    label: Optional[str] = None
    heading: Optional[str] = None

    level: int
    order: int

    page_start: Optional[int] = None
    page_end: Optional[int] = None

    char_start: int
    char_end: int

    raw_text: str
    normalized_text: str

    parent_unit_id: Optional[str] = None

    confidence: float
```

## 4.4 Chunk

```python
class Chunk(BaseModel):
    chunk_id: str
    document_id: str

    structural_unit_ids: list[str]

    text: str
    page_start: int | None = None
    page_end: int | None = None

    char_start: int
    char_end: int

    section_path: list[str] = []

    token_count: int

    metadata: dict = {}
```

## 4.5 Entity Mention + Canonical Entity

```python
# src/kgc/domain/entity.py

class EntityMention(BaseModel):
    mention_id: str
    document_id: str
    chunk_id: str

    text: str
    normalized_text: str

    entity_type: str

    char_start: int
    char_end: int

    confidence: float

    source_unit_id: str | None = None


class CanonicalEntity(BaseModel):
    entity_id: str

    canonical_name: str
    entity_type: str

    aliases: list[str] = []
    identifiers: dict[str, str] = {}

    attributes: dict = {}

    confidence: float = 1.0
```

## 4.6 Event

```python
# src/kgc/domain/event.py

class EventArgument(BaseModel):
    role: str
    entity_mention_id: str | None = None
    literal_value: str | None = None


class ExtractedEvent(BaseModel):
    event_id: str
    event_type: str

    arguments: list[EventArgument]

    document_id: str
    chunk_id: str

    evidence_text: str
    confidence: float
```

## 4.7 Assertion

```python
# src/kgc/domain/assertion.py

from typing import Literal


class AssertionObject(BaseModel):
    kind: Literal["ENTITY", "LITERAL"]

    entity_mention_id: str | None = None

    value: str | int | float | bool | None = None
    datatype: str | None = None


class Assertion(BaseModel):
    assertion_id: str

    subject_mention_id: str

    raw_predicate: str
    canonical_predicate: str | None = None

    object: AssertionObject

    qualifiers: dict = {}

    document_id: str
    chunk_id: str
    structural_unit_id: str | None = None

    evidence_text: str

    char_start: int | None = None
    char_end: int | None = None

    extraction_confidence: float
    grounding_confidence: float | None = None
    canonicalization_confidence: float | None = None

    status: Literal[
        "EXTRACTED",
        "GROUNDED",
        "CANONICALIZED",
        "VALIDATED",
        "REJECTED",
    ] = "EXTRACTED"
```

## 4.8 Acceptance Criteria

STEP 1 hoàn thành khi:

- tất cả model validate bằng Pydantic;
- serialize/deserialize JSON không mất dữ liệu;
- unit test coverage > 90% cho domain models;
- không module nào dùng dict tự do thay thế các core data contracts.

---

# 5. STEP 2 — Document Ingestion

## 5.1 Input

- CSV/SQL metadata.
- OCR `.txt` / OCR JSON.
- MinIO identifiers.
- Page ranges.

## 5.2 Loader interface

```python
from abc import ABC, abstractmethod


class DocumentLoader(ABC):

    @abstractmethod
    def load(self, record) -> Document:
        ...
```

## 5.3 Metadata reconciliation

Không overwrite các giá trị mâu thuẫn.

Ví dụ:

```json
{
  "issued_date": {
    "metadata_value": "2016-01-18",
    "ocr_value": "2016-21-12",
    "selected_value": "2016-01-18",
    "resolution_method": "trusted_metadata",
    "confidence": 0.98
  }
}
```

Tạo class:

```python
class ResolvedField(BaseModel):
    selected_value: str | None
    candidates: list[dict]
    resolution_method: str
    confidence: float
```

## 5.4 Rule ban đầu

Ưu tiên:

```text
Trusted SQL metadata
    >
high-confidence structured OCR field
    >
LLM inferred value
```

LLM không được sửa metadata có độ tin cậy cao mà không lưu conflict record.

## 5.5 Acceptance Criteria

- load thành công 100 file mẫu;
- detect metadata/OCR conflict;
- không mất raw source;
- document_id deterministic.

Khuyến nghị ID:

```python
import hashlib

def make_document_id(key_file_id: str, record_id: str) -> str:
    raw = f"{key_file_id}:{record_id}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]
```

---

# 6. STEP 3 — OCR Normalization

## 6.1 Mục tiêu

Normalize để phục vụ parser/extractor nhưng giữ raw OCR cho audit.

## 6.2 Không làm

Không sửa trực tiếp raw text.

## 6.3 Pipeline normalization

```text
Unicode NFC
→ whitespace cleanup
→ line merge
→ hyphenation repair
→ common OCR symbol correction
→ Vietnamese date normalization
→ document number normalization
→ preserve offsets mapping
```

## 6.4 Offset mapping

Điểm khó nhất: normalized text phải truy ngược về raw text.

```python
class NormalizedText(BaseModel):
    raw_text: str
    normalized_text: str

    # normalized index -> raw index
    index_map: list[int]
```

## 6.5 Interface

```python
class TextNormalizer:

    def normalize(self, text: str) -> NormalizedText:
        ...
```

## 6.6 Rule examples

```python
OCR_REPLACEMENTS = {
    "\u00a0": " ",
    "?.": ".",
}

DATE_PATTERNS = [
    # Chỉ normalize khi confidence đủ cao.
]
```

Không nên dùng regex mạnh tay để tự sửa mọi ngày tháng.

## 6.7 Acceptance Criteria

- raw_text không thay đổi;
- normalized_text sạch hơn;
- evidence span có thể map về raw OCR;
- regression tests với ít nhất 30 OCR noise cases.

---

# 7. STEP 4 — Universal Structure Parser

## 7.1 Mục tiêu

Parser dựa trên **structural grammar**, không dựa trên document class.

## 7.2 Signal categories

### Lexical

```text
Điều N
Khoản N
Mục N
Phần N
Chương N
Căn cứ
Nơi nhận
Phụ lục
Bên A
Bên B
Đại diện
KT.
TL.
TM.
```

### Layout

Nếu OCR có bbox:

```text
x position
y position
font size
bold
center alignment
line height
page location
```

### Numbering

```text
I.
II.
1.
1.1
1.1.1
a)
b)
Điều 1
Khoản 1
```

### Position

```text
top page
bottom page
first page
last page
```

## 7.3 Parser API

```python
class UniversalStructureParser:

    def parse(
        self,
        document: Document
    ) -> list[StructuralUnit]:
        ...
```

## 7.4 Không dùng

```python
if document_type == ...
```

## 7.5 Scoring

```python
score = (
    lexical_score * 0.35
    + numbering_score * 0.20
    + layout_score * 0.25
    + position_score * 0.10
    + context_score * 0.10
)
```

Weights chỉ là baseline, cần tune bằng validation data.

## 7.6 Hierarchy builder

Ví dụ:

```text
SECTION
 └── ARTICLE
      └── CLAUSE
           └── ITEM
```

Nhưng hierarchy phải infer theo level/numbering thay vì cố định theo loại tài liệu.

## 7.7 Output example

```json
{
  "unit_id": "u_001",
  "unit_type": "ARTICLE",
  "label": "Điều 1",
  "level": 2,
  "order": 6,
  "page_start": 56,
  "char_start": 1200,
  "char_end": 1500,
  "confidence": 0.96
}
```

## 7.8 Acceptance Criteria

Gold annotation tối thiểu 100 document:

- Boundary F1 ≥ 0.90.
- Unit Type Macro-F1 ≥ 0.85.
- Hierarchy Parent Accuracy ≥ 0.90.

---

# 8. STEP 5 — Structure-Aware Chunking

## 8.1 Mục tiêu

Chunk không phá:

- Điều/Khoản;
- bảng;
- chữ ký;
- legal basis;
- named entity span;
- event/assertion context.

## 8.2 Strategy

```text
StructuralUnit
    ↓
nếu <= max_tokens → giữ nguyên
    ↓
nếu > max_tokens → split theo child units
    ↓
nếu vẫn > max_tokens → recursive sentence split
    ↓
optional overlap
```

## 8.3 Config

```yaml
chunking:
  max_tokens: 1024
  min_tokens: 128
  overlap_tokens: 80

  preserve_unit_types:
    - ARTICLE
    - CLAUSE
    - TABLE
    - SIGNATURE
```

## 8.4 Chunk ID

```python
def make_chunk_id(document_id, char_start, char_end):
    return f"{document_id}:{char_start}:{char_end}"
```

## 8.5 Context header

Khi gửi LLM:

```text
Document:
  No: ...
  Author: ...

Structure:
  QUYẾT ĐỊNH > Điều 1

Text:
  ...
```

Nhưng không prepend context này vào raw evidence span.

## 8.6 Acceptance Criteria

- ≥ 99% chunks dưới token limit.
- Không split entity span trong gold test.
- Structural Integrity Score được log.
- Mỗi chunk truy ngược được page + structural unit.

---

# 9. STEP 6 — Predicate Registry + Core Ontology

Làm trước extraction để tránh relation explosion.

## 9.1 Core Entity Types

```yaml
entity_types:
  - PERSON
  - ORGANIZATION
  - ORGANIZATION_UNIT
  - DOCUMENT
  - LEGAL_DOCUMENT
  - LOCATION
  - DATE
  - TIME_PERIOD
  - MONEY
  - IDENTIFIER
  - ROLE
  - POSITION
  - ASSET
  - PRODUCT
  - SERVICE
  - COURSE
  - PROGRAM
  - POLICY
  - REGULATION
  - OTHER
```

Không hard-code business logic vào parser.

## 9.2 Core Predicates

```yaml
predicates:

  ISSUED_BY:
    domain: [DOCUMENT]
    range: [PERSON, ORGANIZATION]
    aliases:
      - "ban hành bởi"
      - "do ... ban hành"

  SIGNED_BY:
    domain: [DOCUMENT]
    range: [PERSON]

  REFERENCES:
    domain: [DOCUMENT]
    range: [DOCUMENT, LEGAL_DOCUMENT]

  BASED_ON:
    domain: [DOCUMENT]
    range: [DOCUMENT, LEGAL_DOCUMENT]

  APPLIES_TO:
    domain: [DOCUMENT]
    range: [PERSON, ORGANIZATION, ORGANIZATION_UNIT]

  PART_OF:
    domain: ["*"]
    range: ["*"]

  HAS_ROLE:
    domain: [PERSON]
    range: [ROLE, POSITION]

  EFFECTIVE_FROM:
    domain: [DOCUMENT, POLICY]
    range: [DATE, TIME_PERIOD]
```

## 9.3 Predicate Registry API

```python
class PredicateRegistry:

    def get(self, name: str):
        ...

    def search_alias(self, phrase: str, top_k: int = 10):
        ...

    def validate_domain_range(
        self,
        predicate: str,
        subject_type: str,
        object_type: str
    ) -> bool:
        ...
```

## 9.4 Dynamic Schema

Unknown predicate không bỏ đi:

```json
{
  "raw_predicate": "chịu trách nhiệm thi hành",
  "canonical_predicate": null,
  "status": "SCHEMA_CANDIDATE"
}
```

Sau đó schema induction batch job quyết định:

```text
map vào predicate cũ
hoặc
tạo predicate mới
```

---

# 10. STEP 7 — Entity / Event / Assertion Extraction

## 10.1 Không yêu cầu LLM trả raw free-text

Dùng JSON schema strict.

## 10.2 Extraction input

```json
{
  "document_context": {
    "document_no": "...",
    "author": "...",
    "document_type": "..."
  },
  "structure_context": {
    "section_path": ["...", "Điều 1"]
  },
  "text": "..."
}
```

## 10.3 Extraction output

```json
{
  "entities": [],
  "events": [],
  "assertions": []
}
```

## 10.4 Prompt principles

LLM phải:

1. chỉ extract thông tin xuất hiện trong text;
2. không suy diễn external knowledge;
3. không canonicalize entity identity;
4. giữ nguyên surface form;
5. evidence phải là substring của input;
6. unknown relation được phép giữ raw relation;
7. confidence không thay thế validation.

## 10.5 Base extractor

```python
from abc import ABC, abstractmethod


class KnowledgeExtractor(ABC):

    @abstractmethod
    def extract(self, chunk: Chunk) -> dict:
        ...
```

## 10.6 LLM extractor

```python
class LLMKnowledgeExtractor(KnowledgeExtractor):

    def __init__(
        self,
        llm_client,
        ontology,
        predicate_registry,
    ):
        self.llm = llm_client
        self.ontology = ontology
        self.registry = predicate_registry

    def extract(self, chunk):
        prompt = self._build_prompt(chunk)

        response = self.llm.generate_json(
            prompt=prompt,
            schema=ExtractionResult.model_json_schema()
        )

        return ExtractionResult.model_validate(response)
```

## 10.7 Entity first, assertion second

Khuyến nghị hai-pass:

```text
Pass 1
Entities + identifiers

Pass 2
Events + Assertions referencing entity mention IDs
```

Ổn định hơn one-pass cho model nhỏ 3B–8B.

## 10.8 Acceptance Criteria

Trên gold set:

- Entity F1.
- Relation/Assertion F1.
- Event Argument F1.
- Invalid JSON rate < 1%.
- Unsupported evidence rate < 2%.

---

# 11. STEP 8 — Evidence Grounding

Không tin evidence do LLM trả về mà không validate.

## 11.1 Exact match

```python
def exact_ground(text: str, evidence: str):
    start = text.find(evidence)
    if start < 0:
        return None

    return start, start + len(evidence)
```

## 11.2 Fuzzy match

Khi OCR/LLM minor normalization khác:

```text
exact match
↓ fail
normalized exact
↓ fail
RapidFuzz candidate
↓
semantic span alignment
```

## 11.3 Grounding score

```python
grounding_confidence = (
    exact_score * 0.6
    + fuzzy_score * 0.2
    + entity_overlap_score * 0.2
)
```

## 11.4 Reject rule

Assertion không có grounded evidence:

```text
status = REJECTED
```

hoặc đưa human-review queue.

## 11.5 Provenance

Mỗi assertion bắt buộc có:

```text
document_id
page
chunk_id
structural_unit_id
char_start
char_end
evidence_text
```

Đây là requirement bắt buộc cho GraphRAG citation.

---

# 12. STEP 9 — Bronze KG

Bronze là output sau extraction + grounding.

## 12.1 Bronze chứa

```text
EntityMention
Raw Event
Raw Assertion
Raw Predicate
Evidence
Source provenance
```

Không merge entity.

## 12.2 Storage

Ban đầu có thể lưu JSONL/Parquet:

```text
data/bronze/entities.parquet
data/bronze/events.parquet
data/bronze/assertions.parquet
```

Không cần đẩy thẳng Neo4j.

## 12.3 Lợi ích

- reproducible;
- dễ benchmark;
- không cần rerun LLM khi thay entity resolver;
- audit extraction errors.

---

# 13. STEP 10 — Entity Resolution

Đây là subsystem riêng.

## 13.1 Pipeline

```text
Mention
  ↓
Identifier Exact Match
  ↓
Normalized Name
  ↓
Alias Dictionary
  ↓
Candidate Search in Qdrant
  ↓
String + Context Features
  ↓
Reranker
  ↓
LLM verification (optional)
  ↓
Canonical Entity
```

## 13.2 Candidate Generation

Qdrant collection:

```text
canonical_entities
```

Payload:

```json
{
  "entity_id": "organization:eiu",
  "canonical_name": "Trường Đại học Quốc tế Miền Đông",
  "entity_type": "ORGANIZATION",
  "aliases": [
    "ĐHQTMĐ",
    "EIU"
  ]
}
```

Embedding text:

```text
ENTITY: Trường Đại học Quốc tế Miền Đông
TYPE: ORGANIZATION
ALIASES: ĐHQTMĐ; EIU
```

## 13.3 Feature vector

```python
features = {
    "name_similarity": ...,
    "embedding_similarity": ...,
    "entity_type_match": ...,
    "identifier_match": ...,
    "organization_context_similarity": ...,
    "document_context_similarity": ...,
}
```

## 13.4 Decision

```text
score >= 0.92      AUTO_MERGE
0.75 <= score < .92 VERIFY
score < 0.75       NEW_ENTITY
```

Threshold phải tune bằng validation set.

## 13.5 LLM verification prompt

LLM chỉ nhận Top-K candidate, không search toàn corpus.

```json
{
  "mention": {
    "text": "ĐHQTMĐ",
    "context": "..."
  },
  "candidate": {
    "canonical_name": "Trường Đại học Quốc tế Miền Đông",
    "aliases": ["EIU"]
  }
}
```

Output:

```json
{
  "decision": "SAME_ENTITY",
  "confidence": 0.98,
  "reason": "..."
}
```

## 13.6 Acceptance Criteria

- Pairwise Precision / Recall / F1.
- B-Cubed F1.
- Cluster purity.
- Duplicate Entity Rate.

Production ưu tiên precision hơn recall.

---

# 14. STEP 11 — Predicate Canonicalization

Theo tư tưởng Extract → Define → Canonicalize.

## 14.1 Input

```text
raw predicate:
"chịu trách nhiệm thi hành"
```

## 14.2 Candidate registry search

Search:

```text
RESPONSIBLE_FOR
EXECUTES
APPLIES_TO
...
```

## 14.3 Mapping score

```python
score = (
    embedding_similarity * 0.40
    + lexical_similarity * 0.15
    + domain_range_score * 0.25
    + contextual_llm_score * 0.20
)
```

## 14.4 Unknown predicate

Nếu không match:

```text
SCHEMA_CANDIDATE
```

Batch schema induction:

```text
cluster raw predicates
→ label clusters
→ compare existing registry
→ reviewer/LLM proposal
→ promote canonical predicate
```

Không để mỗi raw verb thành một edge type trong Neo4j.

---

# 15. STEP 12 — Conflict Resolution + Global Fusion

Khi nhiều document nói về cùng một fact.

Ví dụ:

```text
Document A:
X holds role R from 2020

Document B:
X holds role R2 from 2023
```

Đây có thể không phải conflict nếu temporal ranges khác nhau.

## 15.1 Assertion identity key

Không đơn giản:

```text
subject + predicate + object
```

Mà:

```text
subject
predicate
object
temporal qualifiers
scope qualifiers
```

## 15.2 Fusion record

```python
class FusedAssertion(BaseModel):
    fused_assertion_id: str

    subject_entity_id: str
    predicate: str
    object_entity_id: str | None = None
    object_literal: str | None = None

    qualifiers: dict

    supporting_assertion_ids: list[str]
    contradicting_assertion_ids: list[str]

    confidence: float
    status: str
```

## 15.3 Confidence

Baseline:

```text
Extraction confidence
× Grounding confidence
× Entity resolution confidence
× Predicate mapping confidence
× Source reliability
```

Có thể dùng logit/calibration sau.

## 15.4 Gold promotion

Ví dụ:

```text
confidence >= 0.90
AND grounded
AND entity resolution validated
AND no unresolved high-severity conflict
```

→ Gold KG.

---

# 16. STEP 13 — Bronze / Silver / Gold Data Model

## Bronze

```text
raw mentions
raw predicates
raw events
raw assertions
evidence
```

## Silver

```text
canonical entity IDs
canonical predicates
resolved events
fused assertions
conflicts
```

## Gold

```text
validated canonical entities
high-confidence assertions
materialized semantic relationships
citation-ready provenance
```

Khuyến nghị mỗi layer có version:

```text
pipeline_version
ontology_version
predicate_registry_version
model_version
prompt_version
embedding_model_version
```

---

# 17. STEP 14 — Neo4j Schema

## 17.1 Core nodes

```text
Document
StructuralUnit
Chunk
Entity
EntityType
Event
EventType
Assertion
Predicate
Evidence
```

## 17.2 Core edges

```text
(Document)-[:HAS_UNIT]->(StructuralUnit)

(StructuralUnit)-[:HAS_CHILD]->(StructuralUnit)

(StructuralUnit)-[:HAS_CHUNK]->(Chunk)

(Chunk)-[:MENTIONS]->(Entity)

(Entity)-[:INSTANCE_OF]->(EntityType)

(Event)-[:INSTANCE_OF]->(EventType)

(Assertion)-[:SUBJECT]->(Entity)

(Assertion)-[:OBJECT]->(Entity)

(Assertion)-[:PREDICATE]->(Predicate)

(Assertion)-[:SUPPORTED_BY]->(Chunk)

(Document)-[:CONTAINS_ASSERTION]->(Assertion)
```

## 17.3 Constraints

```cypher
CREATE CONSTRAINT document_id_unique IF NOT EXISTS
FOR (n:Document)
REQUIRE n.document_id IS UNIQUE;

CREATE CONSTRAINT entity_id_unique IF NOT EXISTS
FOR (n:Entity)
REQUIRE n.entity_id IS UNIQUE;

CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
FOR (n:Chunk)
REQUIRE n.chunk_id IS UNIQUE;

CREATE CONSTRAINT assertion_id_unique IF NOT EXISTS
FOR (n:Assertion)
REQUIRE n.assertion_id IS UNIQUE;
```

## 17.4 Indices

```cypher
CREATE INDEX entity_name_idx IF NOT EXISTS
FOR (n:Entity)
ON (n.canonical_name);

CREATE INDEX document_no_idx IF NOT EXISTS
FOR (n:Document)
ON (n.document_no);
```

## 17.5 Materialized Semantic Edges

Gold layer có thể tạo:

```text
(:Document)-[:ISSUED_BY]->(:Organization)
(:Document)-[:SIGNED_BY]->(:Person)
(:Document)-[:REFERENCES]->(:Document)
(:Person)-[:HAS_ROLE]->(:Position)
```

Nhưng luôn lưu:

```text
assertion_id
confidence
valid_from
valid_to
```

trên edge hoặc reference về Assertion.

---

# 18. STEP 15 — Qdrant Schema

Không dùng Qdrant thay Neo4j.

Tạo tối thiểu 3 collections.

## 18.1 `document_chunks`

Payload:

```json
{
  "chunk_id": "...",
  "document_id": "...",
  "document_no": "...",
  "page_start": 56,
  "page_end": 56,
  "section_path": ["Điều 1"],
  "unit_types": ["ARTICLE"],
  "text": "...",
  "neo4j_document_id": "..."
}
```

## 18.2 `canonical_entities`

```json
{
  "entity_id": "...",
  "canonical_name": "...",
  "entity_type": "...",
  "aliases": [...]
}
```

## 18.3 `assertions`

```json
{
  "assertion_id": "...",
  "subject_entity_id": "...",
  "predicate": "...",
  "object_repr": "...",
  "document_id": "...",
  "chunk_id": "...",
  "confidence": 0.96
}
```

## 18.4 Vector content

Chunk:

```text
raw semantic chunk text
```

Entity:

```text
canonical_name + aliases + short description
```

Assertion:

```text
subject + predicate + object + qualifiers
```

---

# 19. STEP 16 — Query Router

Không mọi query đều cần graph.

## 19.1 Classes

```text
DOCUMENT_LOOKUP
FACT_LOOKUP
ENTITY_LOOKUP
RELATION_LOOKUP
MULTI_HOP
GLOBAL_SUMMARY
SEMANTIC_SEARCH
HYBRID
```

## 19.2 Router output

```json
{
  "query_type": "FACT_LOOKUP",
  "needs_vector": true,
  "needs_graph": true,
  "graph_hops": 1,
  "top_k": 10
}
```

## 19.3 Rule-first baseline

Trước LLM router, implement heuristic baseline.

Ví dụ:

```text
contains exact document number → DOCUMENT_LOOKUP

contains "ai", "đơn vị nào", "bao nhiêu" + known entity
→ FACT_LOOKUP

contains "liên quan", "gián tiếp", "dẫn tới"
→ MULTI_HOP
```

Sau đó benchmark LLM router.

---

# 20. STEP 17 — Hybrid Retrieval

## 20.1 Retrieval flow

```text
Query
   ↓
Entity Mention Detection
   ↓
Entity Resolution
   ↓
Query Router
   ├─────────────┐
   ▼             ▼
Qdrant          Neo4j
Vector          Graph
Retrieval       Traversal
   └──────┬──────┘
          ↓
Candidate Fusion
          ↓
Reranking
          ↓
Evidence Expansion
          ↓
LLM Answer
          ↓
Citation Validation
```

## 20.2 Candidate fusion

Baseline Reciprocal Rank Fusion:

```python
def rrf(rank, k=60):
    return 1.0 / (k + rank)
```

Final candidate score:

```text
RRF(vector)
+
RRF(graph)
+
entity_match_boost
+
source_quality_boost
```

## 20.3 Graph expansion

Không expand vô hạn.

Default:

```yaml
retrieval:
  graph_hops: 2
  max_nodes: 100
  max_assertions: 50
```

---

# 21. STEP 18 — Answer Generation + Citation

Prompt input:

```text
Question

Resolved Entities

Graph Facts

Evidence Chunks

Source Metadata
```

LLM phải trả:

```json
{
  "answer": "...",
  "citations": [
    {
      "document_id": "...",
      "chunk_id": "...",
      "page": 56
    }
  ],
  "used_assertion_ids": []
}
```

Sau generation phải validate:

```text
cited chunk exists
assertion exists
page exists
claim supported by evidence
```

Không cho LLM tự tạo citation IDs.

---

# 22. STEP 19 — Evaluation Dataset

Gold set phải chứa nhiều loại document.

Khuyến nghị:

```text
Quyết định        100
Công văn          100
Hợp đồng          100
Tờ trình           50
Quy chế            50
Thông báo          50
Phụ lục/Biên bản   50
```

Tổng MVP:

```text
500 documents
```

Nếu nguồn lực hạn chế, bắt đầu 150–200 docs.

## 22.1 Annotation fields

```text
structural units
entities
entity types
entity clusters
events
event arguments
assertions
canonical predicates
evidence spans
temporal qualifiers
```

---

# 23. STEP 20 — Metrics

## 23.1 Structure

```text
Boundary Precision / Recall / F1
Unit Type Macro-F1
Hierarchy Parent Accuracy
```

## 23.2 Entity Extraction

```text
Exact Entity F1
Partial Entity F1
Entity Type F1
```

## 23.3 Relation / Assertion

```text
Predicate F1
Triple F1
Qualifier F1
Evidence Span F1
Unsupported Assertion Rate
```

## 23.4 Entity Resolution

```text
Pairwise F1
B-Cubed F1
Cluster Purity
Duplicate Entity Rate
```

## 23.5 Canonicalization

```text
Predicate Mapping Accuracy
Unknown Predicate Precision
Schema Redundancy Rate
```

## 23.6 Retrieval

```text
Recall@K
Precision@K
MRR
nDCG@K
HitRate@K
```

## 23.7 GraphRAG

```text
Answer Correctness
Faithfulness
Citation Correctness
Citation Completeness
Multi-hop QA Accuracy
Latency
Token Cost
GPU Time
```

---

# 24. STEP 21 — Fair Baselines

## KGC Baselines

```text
B0: LLM direct triples
B1: LLM + fixed schema
B2: Extract → Canonicalize
B3: Extract + Entity Resolution
B4: Full proposed pipeline
```

## Retrieval Baselines

```text
R0: BM25
R1: Dense Vector
R2: Hybrid Sparse + Dense
R3: Graph-only
R4: Vector + Graph
R5: Vector + Graph + Reranker
```

## Chunking

Để fair:

```text
Fixed token
Recursive
Semantic
Structure-aware / SAHC
```

Giữ cố định:

```text
embedding model
LLM
top-K
reranker
dataset
queries
```

---

# 25. STEP 22 — Ablation Study

Rất quan trọng nếu viết paper.

```text
Full system

- OCR normalization
- structural context
- event representation
- entity resolution
- predicate canonicalization
- global fusion
- evidence grounding
- graph retrieval
```

Đo thay đổi:

```text
Triple F1
Entity Resolution F1
Recall@K
QA Accuracy
Citation Accuracy
```

---

# 26. STEP 23 — Experiment Tracking

Log:

```text
run_id
git_commit
dataset_version
prompt_version
model_name
model_revision
temperature
ontology_version
predicate_version
embedding_model
chunking_method
max_tokens
top_k
reranker
metrics
latency
GPU memory
```

Dùng MLflow hoặc W&B.

---

# 27. STEP 24 — CLI

```bash
kgc ingest \
  --metadata data/raw/data.csv \
  --ocr-dir data/raw/ocr

kgc normalize \
  --input data/interim/documents.jsonl

kgc parse-structure \
  --input data/interim/normalized.jsonl

kgc chunk \
  --config configs/base.yaml

kgc extract \
  --model Qwen/Qwen2.5-7B-Instruct

kgc ground

kgc build-bronze

kgc resolve-entities

kgc canonicalize

kgc fuse

kgc build-gold

kgc index-qdrant

kgc index-neo4j

kgc evaluate \
  --dataset data/eval/gold.jsonl
```

Điều này giúp từng stage debug độc lập.

---

# 28. STEP 25 — Pipeline State / Idempotency

Mỗi document:

```text
INGESTED
NORMALIZED
PARSED
CHUNKED
EXTRACTED
GROUNDED
RESOLVED
FUSED
INDEXED
FAILED
```

Mỗi stage phải:

- idempotent;
- có retry;
- lưu error;
- không rerun thành công nếu input/version không đổi.

Cache key:

```text
document_id
+
pipeline_version
+
model_version
+
prompt_version
```

---

# 29. STEP 26 — Docker Compose

Services:

```yaml
services:
  neo4j:
    image: neo4j:5

  qdrant:
    image: qdrant/qdrant:latest

  postgres:
    image: postgres:16

  minio:
    image: minio/minio

  api:
    build: .
```

Không cần Kafka ở MVP.

Khi scale lớn mới xem xét:

```text
Kafka
Celery
Ray
Airflow / Dagster / Prefect
```

---

# 30. STEP 27 — Testing Strategy

## Unit Tests

```text
normalization rules
structure signal scoring
hierarchy builder
predicate registry
entity similarity
ID generation
grounding
```

## Integration Tests

```text
document → chunks
chunks → extraction
extraction → bronze
bronze → silver
silver → Neo4j
chunks → Qdrant
query → hybrid retrieval
```

## Golden Tests

Một số document cố định:

```text
input OCR
expected structures
expected entities
expected assertions
```

Mỗi thay đổi parser/prompt phải chạy regression.

---

# 31. STEP 28 — Suggested Implementation Order

Không implement tất cả cùng lúc.

## Sprint 1 — Core Data Layer

```text
Document models
StructuralUnit
Chunk
EntityMention
Assertion
Event
ID strategy
config system
```

**Output:** stable contracts.

---

## Sprint 2 — Ingestion + Normalization

```text
CSV/SQL reader
OCR loader
metadata reconciliation
text normalization
offset mapping
```

**Output:** normalized documents.

---

## Sprint 3 — Universal Structure Parser

```text
signals
scoring
hierarchy
unit labeling
```

**Output:** structural tree.

---

## Sprint 4 — Structure-Aware Chunking

```text
chunk builder
token control
section path
provenance
```

**Output:** citation-ready chunks.

---

## Sprint 5 — Extraction Baseline

```text
entity extraction
assertion extraction
event extraction
structured JSON output
```

**Output:** Bronze candidates.

---

## Sprint 6 — Grounding

```text
exact evidence matching
fuzzy matching
span alignment
rejection rules
```

**Output:** Bronze KG.

---

## Sprint 7 — Entity Resolution

```text
alias store
candidate retrieval
similarity features
LLM verification
canonical entity store
```

**Output:** canonical entities.

---

## Sprint 8 — Predicate Canonicalization

```text
registry
candidate search
domain/range checks
schema candidate queue
```

**Output:** canonical relations.

---

## Sprint 9 — Graph Fusion

```text
fact grouping
conflict detection
confidence aggregation
Gold promotion
```

**Output:** Silver/Gold KG.

---

## Sprint 10 — Neo4j + Qdrant

```text
graph schema
constraints
vector collections
bulk indexing
```

**Output:** online stores.

---

## Sprint 11 — Hybrid Retrieval

```text
query router
entity resolver
vector retrieval
graph traversal
RRF
reranking
```

**Output:** retrieval API.

---

## Sprint 12 — RAG + Evaluation

```text
answer generation
citation validation
benchmark
ablation
experiment tracking
```

**Output:** end-to-end GraphRAG benchmark.

---

# 32. Minimum Viable Code Milestones

## Milestone M1

Input:

```text
metadata.csv
ocr.txt
```

Output:

```json
Document
```

## M2

```text
Document
→ StructuralUnit[]
```

## M3

```text
StructuralUnit[]
→ Chunk[]
```

## M4

```text
Chunk
→ EntityMention[]
→ Assertion[]
```

## M5

```text
Assertion
→ grounded Assertion
```

## M6

```text
EntityMention[]
→ CanonicalEntity[]
```

## M7

```text
Raw Predicate
→ Canonical Predicate
```

## M8

```text
Bronze
→ Silver
→ Gold
```

## M9

```text
Gold
→ Neo4j + Qdrant
```

## M10

```text
Question
→ Hybrid Retrieval
→ Answer + Citation
```

Chỉ chuyển milestone khi acceptance tests đạt.

---

# 33. API Design

## Extraction API

```http
POST /v1/extract
```

Request:

```json
{
  "document_id": "...",
  "chunk_id": "...",
  "text": "...",
  "section_path": []
}
```

Response:

```json
{
  "entities": [],
  "events": [],
  "assertions": []
}
```

## Retrieval API

```http
POST /v1/search
```

Request:

```json
{
  "query": "...",
  "mode": "auto",
  "top_k": 10
}
```

Response:

```json
{
  "resolved_entities": [],
  "graph_facts": [],
  "chunks": [],
  "scores": {}
}
```

---

# 34. Logging

Mỗi LLM call log:

```text
trace_id
document_id
chunk_id
model
prompt_version
input_tokens
output_tokens
latency
json_valid
retry_count
```

Không log sensitive full document vào external service nếu tài liệu nội bộ.

---

# 35. Security / Governance

Nếu tài liệu nội bộ:

- local LLM hoặc private deployment;
- encrypt MinIO;
- Neo4j credentials riêng;
- Qdrant API key;
- access control theo document;
- log provenance;
- không để embedding retrieval bypass permission filter.

Payload nên có:

```json
{
  "tenant_id": "...",
  "security_level": "...",
  "allowed_groups": []
}
```

và filter trước retrieval.

---

# 36. Graph Versioning

Entity merge có thể sai. Do đó không hard delete.

Ví dụ:

```text
MERGE_EVENT
SPLIT_EVENT
ALIAS_ADD
ASSERTION_REVOKED
ASSERTION_REPLACED
```

Entity:

```json
{
  "entity_id": "...",
  "version": 4,
  "status": "ACTIVE"
}
```

Nếu merge sai phải rollback được.

---

# 37. Human Review Queue

Chỉ review các trường hợp:

```text
low confidence entity merge
new predicate candidate
high-value conflict
unsupported assertion
low OCR quality
ambiguous identifier
```

Priority:

```python
review_priority = (
    uncertainty
    * business_impact
    * entity_centrality
)
```

Không review toàn bộ corpus.

---

# 38. Scaling Strategy

Khi dữ liệu tăng:

## Stage-level parallelism

```text
documents independent
chunks independent
entity candidate search parallel
```

## Batch LLM inference

Dùng:

```text
vLLM continuous batching
```

## Cache

```text
chunk hash
→ extraction result
```

Nếu chunk không thay đổi không gọi lại LLM.

## Entity Resolver

Index canonical entities bằng Qdrant/HNSW.

Không all-pairs comparison.

---

# 39. Research-oriented Variants

Sau khi baseline ổn định, thử:

```text
A. fixed ontology
B. core + dynamic schema
C. fully open schema
```

So sánh:

```text
schema coverage
relation redundancy
canonicalization accuracy
retrieval quality
```

## Event-centric vs Triple-centric

```text
A. pure triples
B. event representation
C. assertion + event hybrid
```

Đây là ablation đáng đưa vào paper.

---

# 40. Đề xuất Contribution cho bài báo

Một hướng paper có thể đóng góp:

> **Structure-Aware Universal Knowledge Graph Construction for Noisy Vietnamese Administrative Documents**

Các contribution:

1. **Universal structure-aware extraction**
   - không cần document-specific parser.

2. **Entity + Event + Assertion representation**
   - tránh mất ngữ cảnh do raw triples.

3. **Provenance-aware KG**
   - mọi fact liên kết tới exact OCR evidence.

4. **Dynamic schema canonicalization**
   - core ontology + open schema candidates.

5. **Global entity resolution**
   - merge entities xuyên document.

6. **Hybrid Neo4j + Qdrant GraphRAG**
   - graph reasoning + semantic evidence retrieval.

---

# 41. Checklist trước khi triển khai production

```text
[ ] Stable Pydantic contracts
[ ] Raw OCR immutable
[ ] Offset mapping
[ ] Universal structure parser
[ ] Structure-aware chunks
[ ] Strict JSON extraction
[ ] Evidence grounding
[ ] Bronze persistence
[ ] Entity resolution benchmark
[ ] Predicate registry
[ ] Unknown predicate handling
[ ] Conflict handling
[ ] Silver/Gold promotion rules
[ ] Neo4j constraints
[ ] Qdrant filters
[ ] Query router
[ ] Hybrid retrieval
[ ] Citation validation
[ ] Security filters
[ ] Pipeline versioning
[ ] Experiment tracking
[ ] Regression tests
[ ] Gold evaluation set
```

---

# 42. File đầu tiên nên code

Bắt đầu bằng:

```text
src/kgc/domain/
```

Sau đó:

```text
src/kgc/ingestion/
```

rồi:

```text
src/kgc/normalization/
```

Không bắt đầu ngay bằng Neo4j hoặc LLM prompt.

Lý do: nếu data contract và provenance không ổn định, toàn bộ downstream code sẽ phải refactor.

---

# 43. Thứ tự sử dụng với Codex

Có thể giao Codex theo từng task độc lập.

## Task 01

> Implement the Pydantic domain models defined in `src/kgc/domain`, including deterministic IDs, JSON serialization, validation, and unit tests.

## Task 02

> Implement document ingestion from metadata CSV and OCR text. Preserve raw metadata, detect conflicts, and return the `Document` model.

## Task 03

> Implement Unicode/OCR normalization with reversible offset mapping. Do not modify raw OCR.

## Task 04

> Implement a document-agnostic structural parser that detects structural units based on lexical, numbering, layout, position, and context signals. Do not branch by document type.

## Task 05

> Implement structure-aware chunking that preserves structural boundaries and source provenance.

## Task 06

> Implement strict JSON entity/event/assertion extraction using the project data contracts. Evidence must be a substring of the source chunk.

## Task 07

> Implement evidence grounding and raw-to-normalized span alignment.

## Task 08

> Implement corpus-level entity resolution using identifier matching, lexical similarity, embedding candidate search, and optional LLM verification.

## Task 09

> Implement canonical predicate registry, domain/range constraints, alias matching, and schema candidate handling.

## Task 10

> Implement global assertion fusion, conflict detection, confidence aggregation, and Bronze/Silver/Gold promotion.

## Task 11

> Implement Neo4j and Qdrant storage adapters with idempotent bulk upsert.

## Task 12

> Implement query routing and hybrid vector + graph retrieval using Reciprocal Rank Fusion.

## Task 13

> Implement GraphRAG answer generation with citation validation.

## Task 14

> Implement benchmark scripts for extraction, entity resolution, retrieval, GraphRAG, and ablation experiments.

---

# 44. Final Target Architecture

```text
                            ┌────────────────────────┐
                            │     Scanned Files      │
                            └───────────┬────────────┘
                                        │
                                        ▼
                            ┌────────────────────────┐
                            │ OCR + Metadata Ingest  │
                            └───────────┬────────────┘
                                        │
                                        ▼
                            ┌────────────────────────┐
                            │ OCR Normalization      │
                            │ + Offset Mapping       │
                            └───────────┬────────────┘
                                        │
                                        ▼
                            ┌────────────────────────┐
                            │ Universal Structure    │
                            │ Parser                 │
                            └───────────┬────────────┘
                                        │
                                        ▼
                            ┌────────────────────────┐
                            │ Structure-aware        │
                            │ Chunking               │
                            └───────────┬────────────┘
                                        │
                                        ▼
                 ┌──────────────────────────────────────────┐
                 │ Entity / Event / Assertion Extraction    │
                 └───────────────────┬──────────────────────┘
                                     │
                                     ▼
                            ┌────────────────────────┐
                            │ Evidence Grounding     │
                            └───────────┬────────────┘
                                        │
                                        ▼
                               ┌────────────────┐
                               │   BRONZE KG    │
                               └───────┬────────┘
                                       │
                           ┌───────────┼─────────────┐
                           ▼           ▼             ▼
                    Entity        Predicate      Conflict
                    Resolution    Canonical.     Detection
                           └───────────┼─────────────┘
                                       │
                                       ▼
                               ┌────────────────┐
                               │   SILVER KG    │
                               └───────┬────────┘
                                       │
                              Validation / Fusion
                                       │
                                       ▼
                               ┌────────────────┐
                               │    GOLD KG     │
                               └───────┬────────┘
                                       │
                         ┌─────────────┴─────────────┐
                         ▼                           ▼
                  ┌──────────────┐            ┌──────────────┐
                  │    Neo4j     │            │    Qdrant    │
                  │ Graph Store  │            │ Vector Store │
                  └──────┬───────┘            └──────┬───────┘
                         │                           │
                         └─────────────┬─────────────┘
                                       ▼
                              ┌─────────────────┐
                              │ Hybrid Retrieval │
                              └────────┬────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │ GraphRAG Answer │
                              │ + Citations     │
                              └─────────────────┘
```

---

# 45. Kết luận triển khai

Thứ tự ưu tiên kỹ thuật:

```text
1. Data contracts
2. Provenance
3. Universal structure parsing
4. Structure-aware chunking
5. Extraction
6. Grounding
7. Entity resolution
8. Predicate canonicalization
9. Global fusion
10. Neo4j/Qdrant
11. Hybrid retrieval
12. Evaluation
```

Điểm quan trọng nhất:

> **Không xem KGC là một lần gọi LLM sinh triplet.**

KGC production-grade phải là một chuỗi:

```text
Extraction
→ Grounding
→ Resolution
→ Canonicalization
→ Fusion
→ Validation
→ Materialization
```

Nếu xây đúng theo thứ tự này, hệ thống có thể mở rộng từ các Quyết định hiện tại sang Hợp đồng, Công văn, Tờ trình, Quy chế, Thông báo và các nhóm văn bản mới mà không cần viết lại toàn bộ pipeline.
