"""Smoke runner tạo chunk artifacts từ toàn bộ OCR TXT trong một thư mục."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from sentence_transformers import SentenceTransformer

from .fixed import FixedTokenChunker
from .recursive import RecursiveTokenChunker
from .sahc import SAHCChunker
from .schema import Chunk, Document
from .semantic import SemanticChunker
from .stats import compute_chunk_stats
from .text_preparation import VietnameseLegalTextParser, normalize_ocr_txt
from .tokenizer_utils import token_length


DEFAULT_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_documents(input_dir: Path) -> tuple[list[Document], list[dict[str, Any]], str]:
    """Load đúng file ``*.txt`` trực tiếp trong input_dir theo thứ tự ổn định."""

    paths = sorted(path for path in input_dir.glob("*.txt") if path.is_file())
    if not paths:
        raise ValueError(f"Không tìm thấy file .txt trong {input_dir}")

    documents: list[Document] = []
    inputs: list[dict[str, Any]] = []
    dataset_hasher = hashlib.sha256()
    for path in paths:
        raw = path.read_bytes()
        raw_hash = _sha256_bytes(raw)
        text = normalize_ocr_txt(raw.decode("utf-8-sig"))
        normalized_hash = _sha256_bytes(text.encode("utf-8"))
        dataset_hasher.update(path.name.encode("utf-8"))
        dataset_hasher.update(normalized_hash.encode("ascii"))
        documents.append(
            Document(
                document_id=path.stem,
                text=text,
                source_path=str(path),
                metadata={
                    "source_file": path.name,
                    "raw_sha256": raw_hash,
                    "normalized_sha256": normalized_hash,
                },
            )
        )
        inputs.append(
            {
                "file": path.name,
                "bytes": len(raw),
                "raw_sha256": raw_hash,
                "normalized_sha256": normalized_hash,
            }
        )
    return documents, inputs, dataset_hasher.hexdigest()


def _git_commit(project_root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _model_revision(model_name: str) -> str | None:
    cache_name = "models--" + model_name.replace("/", "--")
    ref = Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else None


def _validate_chunks(chunks: list[Chunk], tokenizer: Any, max_tokens: int) -> None:
    identifiers = [chunk.chunk_id for chunk in chunks]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate chunk ID trong artifact")
    for chunk in chunks:
        if not chunk.text.strip():
            raise ValueError(f"Empty chunk: {chunk.chunk_id}")
        measured = token_length(tokenizer, chunk.text)
        recorded = int(chunk.metadata.get("token_length", measured))
        if measured != recorded:
            chunk.metadata["boundary_token_length"] = recorded
            chunk.metadata["token_length"] = measured
            chunk.metadata["retokenized_after_decode"] = True
        if measured > max_tokens:
            raise ValueError(
                f"Chunk {chunk.chunk_id} có {measured} token, vượt max={max_tokens}"
            )


def _write_artifact(
    *,
    output_root: Path,
    profile_name: str,
    chunks: list[Chunk],
    tokenizer: Any,
    config: dict[str, Any],
    common_manifest: dict[str, Any],
) -> Path:
    target = output_root / profile_name
    if target.exists():
        raise FileExistsError(f"Artifact đã tồn tại, không overwrite: {target}")
    output_root.mkdir(parents=True, exist_ok=True)

    fingerprint_payload = {
        "dataset_hash": common_manifest["normalized_dataset_sha256"],
        "chunker": config,
        "tokenizer": common_manifest["tokenizer_model"],
        "tokenizer_revision": common_manifest["model_revision"],
    }
    fingerprint = _sha256_bytes(
        json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )

    with tempfile.TemporaryDirectory(prefix=f".{profile_name}__", dir=output_root) as temp_name:
        temp = Path(temp_name)
        chunks_text = "".join(
            json.dumps(chunk.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            for chunk in chunks
        )
        (temp / "chunks.jsonl").write_text(chunks_text, encoding="utf-8")
        stats = compute_chunk_stats(chunks, tokenizer)
        (temp / "stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        snapshot = {"profile": profile_name, **config}
        (temp / "config.snapshot.yaml").write_text(
            yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        manifest = {
            **common_manifest,
            "profile": profile_name,
            "chunk_method": config["method"],
            "chunk_count": len(chunks),
            "artifact_fingerprint": fingerprint,
            "files": {
                "chunks": "chunks.jsonl",
                "stats": "stats.json",
                "config_snapshot": "config.snapshot.yaml",
            },
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, target)
    return target


def run(
    *,
    project_root: Path,
    input_dir: Path,
    output_root: Path,
    model_name: str,
    selected_methods: set[str] | None = None,
    run_id: str | None = None,
) -> list[Path]:
    documents, input_manifest, dataset_hash = load_documents(input_dir)
    model = SentenceTransformer(
        model_name,
        local_files_only=True,
        device="cpu",
    )
    tokenizer = model.tokenizer
    model_limit = int(model.max_seq_length)
    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    content_limit = model_limit - special_tokens
    if content_limit <= 0:
        raise ValueError("Model context không đủ cho content token")

    overlap = min(32, max(0, content_limit // 8))
    semantic_min = min(64, content_limit)
    semantic_target = min(128, content_limit)
    parser = VietnameseLegalTextParser()

    available_methods: list[tuple[str, Any, dict[str, Any]]] = [
        (
            f"fixed__{content_limit}__{overlap}",
            FixedTokenChunker(tokenizer, chunk_size=content_limit, overlap=overlap),
            {"method": "fixed", "chunk_size": content_limit, "overlap": overlap},
        ),
        (
            f"recursive__{content_limit}__{overlap}",
            RecursiveTokenChunker(tokenizer, chunk_size=content_limit, overlap=overlap),
            {
                "method": "recursive",
                "chunk_size": content_limit,
                "overlap": overlap,
                "separators": list(RecursiveTokenChunker.DEFAULT_SEPARATORS),
            },
        ),
        (
            f"semantic__p90__max{content_limit}",
            SemanticChunker(
                tokenizer,
                model,
                breakpoint_mode="percentile",
                breakpoint_percentile=90,
                buffer_size=0,
                min_tokens=semantic_min,
                target_tokens=semantic_target,
                max_tokens=content_limit,
                semantic_model_name=model_name,
            ),
            {
                "method": "semantic",
                "semantic_model": model_name,
                "breakpoint_mode": "percentile",
                "breakpoint_percentile": 90,
                "buffer_size": 0,
                "min_tokens": semantic_min,
                "target_tokens": semantic_target,
                "max_tokens": content_limit,
            },
        ),
        (
            f"sahc__max{content_limit}",
            SAHCChunker(
                parser,
                tokenizer,
                min_tokens=semantic_min,
                target_tokens=semantic_target,
                max_tokens=content_limit,
                parser_input="document",
            ),
            {
                "method": "sahc",
                "parser": parser.name,
                "source_mode": "txt_structure_heuristic",
                "min_tokens": semantic_min,
                "target_tokens": semantic_target,
                "max_tokens": content_limit,
            },
        ),
    ]
    if selected_methods:
        available_names = {config["method"] for _, _, config in available_methods}
        unknown = selected_methods - available_names
        if unknown:
            raise ValueError(
                f"Chunking method không hỗ trợ: {', '.join(sorted(unknown))}"
            )
        available_methods = [
            item for item in available_methods if item[2]["method"] in selected_methods
        ]

    if run_id is not None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
            raise ValueError("run_id chỉ được chứa chữ, số, dấu chấm, gạch dưới hoặc gạch ngang")
        available_methods = [
            (f"{profile}__{run_id}", chunker, config)
            for profile, chunker, config in available_methods
        ]

    run_timestamp = datetime.now(timezone.utc).isoformat()
    common_manifest = {
        "artifact_type": "chunking_smoke_test",
        "run_id": run_id,
        "created_at_utc": run_timestamp,
        "input_directory": str(input_dir),
        "input_file_count": len(documents),
        "input_files": input_manifest,
        "normalized_dataset_sha256": dataset_hash,
        "normalizer": "normalize_ocr_txt_v1",
        "tokenizer_model": model_name,
        "semantic_boundary_model": model_name,
        "model_revision": _model_revision(model_name),
        "model_max_seq_length_including_special_tokens": model_limit,
        "special_tokens_per_single_sequence": special_tokens,
        "safe_content_token_limit": content_limit,
        "was_truncated": False,
        "git_commit": _git_commit(project_root),
        "python_version": platform.python_version(),
        "packages": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "sentence-transformers", "transformers", "torch", "PyYAML")
        },
        "notes": [
            "TXT content was treated only as corpus data.",
            "SAHC artifact uses a deterministic TXT structure heuristic, not OCR JSON layout SAHC-v2.",
            "token_length is re-measured from artifact text; boundary_token_length preserves the pre-decode window length when they differ.",
            "No embedding artifact, Qdrant indexing, retrieval, or evaluation was run.",
        ],
    }

    generated: list[Path] = []
    chunk_sets: list[tuple[str, list[Chunk], dict[str, Any]]] = []
    for profile, chunker, config in available_methods:
        chunks = [chunk for document in documents for chunk in chunker.split(document)]
        _validate_chunks(chunks, tokenizer, content_limit)
        chunk_sets.append((profile, chunks, config))

    for profile, chunks, config in chunk_sets:
        generated.append(
            _write_artifact(
                output_root=output_root,
                profile_name=profile,
                chunks=chunks,
                tokenizer=tokenizer,
                config=config,
                common_manifest=common_manifest,
            )
        )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--input-dir", type=Path, default=Path("data/file_contents"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/chunks"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--method",
        action="append",
        choices=("fixed", "recursive", "semantic", "sahc"),
        help="Chỉ chạy method được chọn; có thể truyền nhiều lần. Mặc định chạy cả bốn.",
    )
    parser.add_argument(
        "--timestamp-output",
        action="store_true",
        help="Thêm timestamp vào tên profile để các lần debug không overwrite nhau.",
    )
    args = parser.parse_args()

    run_id = None
    if args.timestamp_output:
        run_id = datetime.now(timezone.utc).strftime("debug-%Y%m%dT%H%M%S%fZ")

    generated = run(
        project_root=args.project_root.resolve(),
        input_dir=args.input_dir.resolve(),
        output_root=args.output_root.resolve(),
        model_name=args.model,
        selected_methods=set(args.method) if args.method else None,
        run_id=run_id,
    )
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
