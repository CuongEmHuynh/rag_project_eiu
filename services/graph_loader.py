"""Nạp đồ thị ngữ nghĩa vào Neo4j bằng QUY TẮC (regex) từ metadata CSV, không dùng LLM.

Giữ tương thích với truy vấn cũ trong hybrid_vec_knowgraph.py:
    (Document)-[:DESCRIBES]->(Event {type})-[:APPLIES_TO]->(Person {name}),  (Document)-[:MENTIONS]->(Person)
và bổ sung:
    - Person.id = person:{MSSV} khi có MSSV (định danh duy nhất), nếu không thì băm tên đã bỏ dấu. Khác `normalize_id`
      cũ (thay ký tự có dấu bằng '_' nên "Lương" và "Lường" trùng id).
    - Person.name_folded (tên không dấu, chữ thường) để khớp tên bất kể dấu/hoa thường.
    - Document.kind (rut_mon_W | chuyen_diem | khac), Document.key_file_id, Document.file_id.
    - Document.id = cột `Id` của CSV, chuẩn hóa chữ thường (payload Qdrant lưu chữ hoa; bộ lọc phải không phân biệt hoa thường).

AN TOÀN: chỉ dùng MERGE/SET (chạy lại nhiều lần không nhân bản), không DELETE. Mặc định là DRY-RUN: in kế hoạch và không ghi.
Chỉ ghi khi có --apply. Thông tin kết nối đọc từ biến môi trường (.env): NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD.

Dùng:
  python services/graph_loader.py                 # dry-run, in kế hoạch
  python services/graph_loader.py --apply         # ghi vào Neo4j
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import unicodedata
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "query_data2.csv"
SOURCE_TAG = "rule_v1"

CONSTRAINTS = [
    "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT person_id IF NOT EXISTS FOR (p:Person) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT event_id IF NOT EXISTS FOR (e:Event) REQUIRE e.id IS UNIQUE",
]

DOCUMENT_CYPHER = """
MERGE (d:Document {id: $id})
SET d.no = $no, d.date = $date, d.page = $page, d.summary = $summary, d.kind = $kind,
    d.key_file_id = $key_file_id, d.file_id = $file_id, d.source = $source
"""

EVENT_CYPHER = """
MATCH (d:Document {id: $doc_id})
MERGE (e:Event {id: $event_id})
SET e.type = 'DECISION', e.subtype = $subtype, e.description = $summary, e.source = $source
MERGE (d)-[:DESCRIBES]->(e)
"""

PERSON_CYPHER = """
MATCH (d:Document {id: $doc_id}), (e:Event {id: $event_id})
MERGE (p:Person {id: $person_id})
SET p.name = $name, p.name_folded = $name_folded, p.mssv = $mssv, p.mssv_new = $mssv_new, p.source = $source
MERGE (d)-[:MENTIONS]->(p)
MERGE (e)-[:APPLIES_TO]->(p)
"""


def fold(text: str) -> str:
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D").lower()
    return re.sub(r"\s+", " ", s).strip()


def person_key(name: str, mssv: str | None) -> str:
    """Khóa Person ổn định: theo MSSV nếu có, nếu không thì băm tên đã bỏ dấu (không gộp nhầm các tên chỉ khác dấu... trừ khi
    thực sự cùng tên không dấu, trường hợp cần MSSV để phân biệt)."""
    if mssv:
        return f"person:{mssv}"
    return "person:name-" + hashlib.sha1(fold(name).encode("utf-8")).hexdigest()[:12]


def classify(summary: str) -> tuple[str, str | None]:
    low = (summary or "").lower()
    if "rút môn học" in low:
        return "rut_mon_W", "WITHDRAW_COURSE_W"
    if "chuyển điểm" in low:
        return "chuyen_diem", "GRADE_TRANSFER"
    return "khac", None


def parse_rows(csv_path: str | Path) -> list[dict]:
    """Đọc CSV và trích xuất bản ghi Document/Event/Person bằng quy tắc."""
    out = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            doc_id = (row.get("Id") or "").strip().lower()
            if not doc_id:
                continue
            summary = (row.get("Summary") or "").strip()
            kind, subtype = classify(summary)
            rec = {
                "id": doc_id, "no": (row.get("No") or "").strip(), "date": (row.get("DateDocument") or "").strip(),
                "page": (row.get("Page") or "").strip(), "summary": summary, "kind": kind, "subtype": subtype,
                "key_file_id": (row.get("KeyFileId") or "").strip().lower(),
                "file_id": (row.get("FileIdMinio") or "").strip().lower(),
                "event_id": f"event:{doc_id}", "person": None,
            }
            m = re.search(r"sinh viên\s+(.+?)\s*[-–]\s*(\d{10})", summary)
            if m:
                name, mssv = re.sub(r"\s+", " ", m.group(1)).strip(), m.group(2)
                new = re.search(r"mã số sinh viên mới\s*(\d{10})", summary)
                rec["person"] = {"person_id": person_key(name, mssv), "name": name, "name_folded": fold(name),
                                 "mssv": mssv, "mssv_new": new.group(1) if new else None}
            out.append(rec)
    return out


def build_plan(records: list[dict]) -> list[tuple[str, dict]]:
    """Danh sách (cypher, tham số) theo thứ tự thực hiện (không gồm ràng buộc)."""
    plan: list[tuple[str, dict]] = []
    for r in records:
        plan.append((DOCUMENT_CYPHER, {"id": r["id"], "no": r["no"], "date": r["date"], "page": r["page"],
                                       "summary": r["summary"], "kind": r["kind"], "key_file_id": r["key_file_id"],
                                       "file_id": r["file_id"], "source": SOURCE_TAG}))
        plan.append((EVENT_CYPHER, {"doc_id": r["id"], "event_id": r["event_id"], "subtype": r["subtype"],
                                    "summary": r["summary"], "source": SOURCE_TAG}))
        if r["person"]:
            plan.append((PERSON_CYPHER, {"doc_id": r["id"], "event_id": r["event_id"], "source": SOURCE_TAG, **r["person"]}))
    return plan


def connect():
    from dotenv import load_dotenv
    from neo4j import GraphDatabase
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise SystemExit("Thiếu NEO4J_PASSWORD (đặt trong .env)")
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    return uri, GraphDatabase.driver(uri, auth=(os.getenv("NEO4J_USER", "neo4j"), password))


def counts(driver) -> dict:
    from neo4j import READ_ACCESS
    with driver.session(default_access_mode=READ_ACCESS) as s:
        return {
            "nodes": s.run("MATCH (n) RETURN count(n) AS c").single()["c"],
            "Document": s.run("MATCH (n:Document) RETURN count(n) AS c").single()["c"],
            "Person": s.run("MATCH (n:Person) RETURN count(n) AS c").single()["c"],
            "Event": s.run("MATCH (n:Event) RETURN count(n) AS c").single()["c"],
            "relationships": s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"],
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--apply", action="store_true", help="ghi vào Neo4j (mặc định chỉ in kế hoạch)")
    ap.add_argument("--no-constraints", action="store_true", help="không tạo ràng buộc unique")
    ap.add_argument("--no-connect", action="store_true", help="dry-run không kết nối Neo4j")
    a = ap.parse_args(argv)

    records = parse_rows(a.csv)
    plan = build_plan(records)
    with_person = [r for r in records if r["person"]]
    print(f"CSV: {a.csv}")
    print(f"Document: {len(records)} | Event: {len(records)} | Person (theo MSSV): {len({r['person']['person_id'] for r in with_person})}"
          f" | câu lệnh MERGE: {len(plan)}")
    print("\n{:<5} {:<24} {:<12} {:<18} {}".format("#", "Số hiệu", "kind", "MSSV", "Person"))
    for i, r in enumerate(records, 1):
        p = r["person"]
        print("{:<5} {:<24} {:<12} {:<18} {}".format(i, r["no"][:24], r["kind"], p["mssv"] if p else "-", p["name"] if p else "-"))

    if not a.apply:
        print("\n[DRY-RUN] Chưa ghi gì. Câu lệnh sẽ chạy:")
        if not a.no_constraints:
            for c in CONSTRAINTS:
                print("  " + c)
        for name, cy in (("Document", DOCUMENT_CYPHER), ("Event", EVENT_CYPHER), ("Person", PERSON_CYPHER)):
            print(f"\n-- {name}:{cy.rstrip()}")
        if not a.no_connect:
            try:
                uri, driver = connect()
                print(f"\nNeo4j đích: {uri}; hiện có: {counts(driver)}")
                driver.close()
            except Exception as exc:  # dry-run không được thất bại vì kết nối
                print(f"\n(Không kiểm tra được Neo4j đích: {type(exc).__name__}: {exc})")
        print("\nChạy lại với --apply để ghi.")
        return 0

    uri, driver = connect()
    before = counts(driver)
    print(f"\n[APPLY] Neo4j: {uri}; trước khi nạp: {before}")
    with driver.session() as s:
        if not a.no_constraints:
            for c in CONSTRAINTS:
                s.run(c).consume()
        for cypher, params in plan:
            s.execute_write(lambda tx, c=cypher, p=params: tx.run(c, **p).consume())
    after = counts(driver)
    driver.close()
    print(f"Sau khi nạp: {after}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
