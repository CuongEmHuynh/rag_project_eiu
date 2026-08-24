"""Chuẩn hoá OCR TXT và parse cấu trúc tối thiểu cho artifact smoke test.

Nội dung TXT luôn được coi là dữ liệu. Module không diễn giải hay thực thi bất kỳ
chỉ dẫn nào có thể xuất hiện trong tài liệu.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .schema import Document


_ARTICLE_RE = re.compile(r"^\s*Điều\s+(\d+[A-Za-z]?)\s*[:.\-]?", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"^\s*(\d{1,3})[.)]\s+")
_POINT_RE = re.compile(r"^\s*([a-zđ])[.)]\s+", re.IGNORECASE)
_RECIPIENT_RE = re.compile(r"^\s*Nơi\s+nhận\s*[:.]?", re.IGNORECASE)
_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)


def normalize_ocr_txt(text: str) -> str:
    """Chuẩn hoá deterministic, giữ paragraph và serialize HTML table theo hàng."""

    from bs4 import BeautifulSoup

    normalized = unicodedata.normalize("NFC", text).replace("\ufeff", "")
    normalized = normalized.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")

    def replace_table(match: re.Match[str]) -> str:
        soup = BeautifulSoup(match.group(0), "html.parser")
        rows: list[list[str]] = []
        for row in soup.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()
                for cell in row.find_all(["th", "td"])
            ]
            if any(cells):
                rows.append(cells)
        if not rows:
            plain = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
            return f"\nBảng | {plain}\n" if plain else "\n"

        header = rows[0]
        serialized: list[str] = []
        for row_index, row in enumerate(rows[1:] or rows):
            pairs: list[str] = []
            for column_index, value in enumerate(row):
                label = header[column_index] if rows[1:] and column_index < len(header) else f"Cột {column_index + 1}"
                pairs.append(f"{label}: {value}")
            serialized.append(f"Bảng | Hàng {row_index + 1} | " + " | ".join(pairs))
        return "\n" + "\n".join(serialized) + "\n"

    normalized = _TABLE_RE.sub(replace_table, normalized)
    if "<" in normalized and ">" in normalized:
        normalized = BeautifulSoup(normalized, "html.parser").get_text("\n")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    output: list[str] = []
    blank = False
    for line in lines:
        if line:
            output.append(line)
            blank = False
        elif output and not blank:
            output.append("")
            blank = True
    return "\n".join(output).strip()


@dataclass(slots=True)
class _PendingNode:
    node_id: str
    node_type: str
    parent_id: str | None
    level: int
    section_path: list[str]
    lines: list[str]
    start_char: int
    end_char: int


class VietnameseLegalTextParser:
    """Structure-aware parser nhẹ cho TXT không có thông tin layout/page block.

    Parser nhận diện Điều/Khoản/Điểm/Nơi nhận và table row đã serialize. Kết quả
    dùng cho SAHC adapter smoke test; manifest phải ghi rõ đây là TXT heuristic.
    """

    name = "vietnamese_legal_txt_heuristic_v1"

    def parse(self, document: Document) -> list[dict[str, Any]]:
        root_id = f"{document.document_id}:root"
        article_id: str | None = None
        clause_id: str | None = None
        section_path: list[str] = []
        pending: _PendingNode | None = None
        nodes: list[dict[str, Any]] = []
        sequence = 0
        clause_label: str | None = None

        def flush() -> None:
            nonlocal pending
            if pending is None:
                return
            # Lấy lại đúng span từ normalized document để giữ cả blank line giữa
            # các paragraph; tự join non-empty lines sẽ làm char offset sai.
            text = document.text[pending.start_char:pending.end_char]
            if text:
                nodes.append(
                    {
                        "node_id": pending.node_id,
                        "text": text,
                        "parent_id": pending.parent_id,
                        "level": pending.level,
                        "section_path": list(pending.section_path),
                        "start_char": pending.start_char,
                        "end_char": pending.end_char,
                        "metadata": {
                            "node_type": pending.node_type,
                            "parser": self.name,
                        },
                    }
                )
            pending = None

        def begin(
            node_type: str,
            line: str,
            start: int,
            end: int,
            *,
            parent_id: str | None,
            level: int,
            path: list[str],
            stable_label: str,
        ) -> None:
            nonlocal pending, sequence
            flush()
            sequence += 1
            pending = _PendingNode(
                node_id=f"{document.document_id}:{stable_label}:{sequence:04d}",
                node_type=node_type,
                parent_id=parent_id,
                level=level,
                section_path=list(path),
                lines=[line],
                start_char=start,
                end_char=end,
            )

        cursor = 0
        for raw_line in document.text.splitlines(keepends=True):
            line = raw_line.strip()
            line_start = cursor + (len(raw_line) - len(raw_line.lstrip()))
            line_end = cursor + len(raw_line.rstrip("\r\n"))
            cursor += len(raw_line)
            if not line:
                continue

            article_match = _ARTICLE_RE.match(line)
            clause_match = _CLAUSE_RE.match(line) if article_id else None
            point_match = _POINT_RE.match(line) if article_id else None

            if article_match:
                label = f"Điều {article_match.group(1)}"
                article_id = f"{document.document_id}:article:{article_match.group(1).lower()}"
                clause_id = None
                clause_label = None
                section_path = [label]
                begin(
                    "article", line, line_start, line_end,
                    parent_id=root_id, level=1, path=section_path,
                    stable_label=f"article-{article_match.group(1).lower()}",
                )
            elif clause_match:
                label = f"Khoản {clause_match.group(1)}"
                clause_id = f"{article_id}:clause:{clause_match.group(1)}"
                clause_label = label
                begin(
                    "clause", line, line_start, line_end,
                    parent_id=article_id, level=2, path=[*section_path[:1], label],
                    stable_label=f"clause-{clause_match.group(1)}",
                )
            elif point_match:
                label = f"Điểm {point_match.group(1).lower()}"
                begin(
                    "point", line, line_start, line_end,
                    parent_id=clause_id or article_id, level=3 if clause_id else 2,
                    path=[*section_path[:1], *([clause_label] if clause_label else []), label],
                    stable_label=f"point-{point_match.group(1).lower()}",
                )
            elif line.startswith("Bảng |"):
                begin(
                    "table_row", line, line_start, line_end,
                    parent_id=clause_id or article_id or root_id,
                    level=3 if clause_id else 2,
                    path=[*section_path[:1], "Bảng"], stable_label="table-row",
                )
            elif _RECIPIENT_RE.match(line):
                article_id = None
                clause_id = None
                clause_label = None
                section_path = ["Nơi nhận"]
                begin(
                    "recipients", line, line_start, line_end,
                    parent_id=root_id, level=1, path=section_path,
                    stable_label="recipients",
                )
            elif pending is None:
                begin(
                    "preamble", line, line_start, line_end,
                    parent_id=root_id, level=1, path=["Mở đầu"], stable_label="preamble",
                )
            else:
                pending.lines.append(line)
                pending.end_char = line_end

        flush()
        return nodes
