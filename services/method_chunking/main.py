"""Chạy thử Fixed, Recursive, Semantic và SAHC chunking trên dữ liệu OCR TXT."""

from pathlib import Path

from sentence_transformers import SentenceTransformer

from .base import BaseChunker
from .fixed import FixedTokenChunker
from .recursive import RecursiveTokenChunker
from .sahc import SAHCChunker
from .schema import Chunk, Document
from .semantic import SemanticChunker
from .stats import compute_chunk_stats
from .text_preparation import VietnameseLegalTextParser, normalize_ocr_txt


BGE_M3_MODEL = "BAAI/bge-m3"


def load_documents(paths_content: list[Path]) -> list[Document]:
    """Đọc và chuẩn hoá các file TXT thành Common Document schema."""

    documents: list[Document] = []

    for path in paths_content:
        raw_text = path.read_text(encoding="utf-8-sig")
        normalized_text = normalize_ocr_txt(raw_text)

        if not normalized_text:
            continue

        documents.append(
            Document(
                document_id=path.stem,
                text=normalized_text,
                source_path=str(path),
                metadata={"source_file": path.name},
            )
        )

    return documents


def create_chunkers(
    semantic_model: SentenceTransformer,
) -> dict[str, BaseChunker]:
    """Khởi tạo bốn phương pháp bằng cùng tokenizer của BGE-M3."""

    tokenizer = semantic_model.tokenizer

    fixed_chunker = FixedTokenChunker(
        tokenizer=tokenizer,
        chunk_size=512,
        overlap=64,
    )

    recursive_chunker = RecursiveTokenChunker(
        tokenizer=tokenizer,
        chunk_size=512,
        overlap=64,
    )

    semantic_chunker = SemanticChunker(
        tokenizer=tokenizer,
        semantic_model=semantic_model,
        breakpoint_mode="percentile",
        breakpoint_percentile=90,
        buffer_size=1,
        min_tokens=128,
        target_tokens=512,
        max_tokens=768,
        semantic_model_name=BGE_M3_MODEL,
    )

    # Dữ liệu đầu vào là TXT nên SAHC dùng parser cấu trúc deterministic cho
    # Điều/Khoản/Điểm/Nơi nhận và các hàng bảng đã được chuẩn hoá.
    sahc_parser = VietnameseLegalTextParser()
    sahc_chunker = SAHCChunker(
        sahc_parser=sahc_parser,
        tokenizer=tokenizer,
        min_tokens=128,
        target_tokens=512,
        max_tokens=768,
        fallback_overlap=64,
        parser_input="document",
    )

    return {
        "fixed": fixed_chunker,
        "recursive": recursive_chunker,
        "semantic": semantic_chunker,
        "sahc": sahc_chunker,
    }


def run_chunker(
    chunker: BaseChunker,
    documents: list[Document],
) -> list[Chunk]:
    """Chạy một chunker trên toàn bộ documents."""

    return [
        chunk
        for document in documents
        for chunk in chunker.split(document)
    ]




def main() -> dict[str, list[Chunk]]:
    # # 1. Load data
    # input_dir = Path("data/file_contents")
    # paths_content = sorted(path for path in input_dir.glob("*.txt") if path.is_file())
    # paths_content = sorted(
    #     path for path in input_dir.glob("*.txt") if path.is_file()
    # )
    # if not paths_content:
    #     raise ValueError(f"Không tìm thấy file .txt trong {input_dir.resolve()}")

    # documents = load_documents(paths_content)
    # if not documents:
    #     raise ValueError("Không có document hợp lệ sau bước chuẩn hoá")

    # # 2. Tải BGE-M3. Lần đầu SentenceTransformer sẽ tải model từ Hugging Face;
    # # các lần sau sẽ đọc model từ cache cục bộ.
    # print(f"Đang tải semantic model: {BGE_M3_MODEL}")
    # semantic_model = SentenceTransformer(BGE_M3_MODEL)

    # # 3. Khởi tạo và chạy từng phương pháp chunking.
    # chunkers = create_chunkers(semantic_model)
    # results: dict[str, list[Chunk]] = {}

    # for method, chunker in chunkers.items():
    #     chunks = run_chunker(chunker, documents)
    #     results[method] = chunks
        

    #     stats = compute_chunk_stats(chunks, semantic_model.tokenizer)
    #     print("content",results[method])

    #     # print(f"{method}: {stats}")

    # return results

    #Search embedding
    embedding_search()


if __name__ == "__main__":
    main()
