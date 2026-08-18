"""Copy source PDFs, extract page text, and make page-preserving RAG chunks.

The source archive at D:\jinrong\PDF is never modified. This script copies PDFs
to rag_docs/raw and writes page/chunk JSONL files with citation metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError as exc:
    raise SystemExit("Missing pypdf. Run: python -m pip install -r requirements-rag.txt") from exc


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def low_value_page_reason(page_no: int, text: str) -> str | None:
    """Detect cover, contents and editorial pages that hurt retrieval quality."""
    compact = re.sub(r"\s+", "", text).lower()
    explicit_markers = (
        "目录", "contents", "编写组", "编写人员", "指导小组", "编辑委员会",
        "总纂", "主编", "责任编辑", "出版发行", "版权声明", "版权页", "图书在版编目",
    )
    if any(marker in compact for marker in explicit_markers):
        return "front_matter_marker"
    if page_no <= 5 and len(compact) < 260:
        return "short_front_matter"
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_page(text: str, size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = max(text.rfind(mark, start, end) for mark in "。！？；.!?;")
            if boundary > start + size // 2:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def load_source_metadata(source_dir: Path) -> dict[str, dict]:
    manifest = source_dir / "sources_manifest.json"
    if not manifest.exists():
        return {}
    try:
        rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
        return {row["file_name"]: row for row in rows if row.get("download_status") == "downloaded"}
    except (json.JSONDecodeError, KeyError) as exc:
        raise SystemExit(f"Cannot read source manifest: {manifest}: {exc}") from exc


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path(r"D:\jinrong\PDF"))
    parser.add_argument("--rag-root", type=Path, default=project_root / "rag_docs")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--refresh", action="store_true", help="Replace copies already in rag_docs/raw.")
    args = parser.parse_args()

    if args.chunk_size <= args.chunk_overlap:
        raise SystemExit("chunk-size must be greater than chunk-overlap")
    if not args.source_dir.is_dir():
        raise SystemExit(f"Source directory not found: {args.source_dir}")

    raw_dir = args.rag_root / "raw"
    metadata_dir = args.rag_root / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    source_metadata = load_source_metadata(args.source_dir)
    source_pdfs = sorted(args.source_dir.glob("*.pdf"))
    if not source_pdfs:
        raise SystemExit(f"No PDFs found in: {args.source_dir}")

    pages: list[dict] = []
    chunks: list[dict] = []
    documents: list[dict] = []
    skipped_pages = 0
    filtered_pages = 0
    filtered_page_reasons: dict[str, int] = {}
    for source_pdf in source_pdfs:
        target_pdf = raw_dir / source_pdf.name
        if args.refresh or not target_pdf.exists():
            shutil.copy2(source_pdf, target_pdf)

        source = source_metadata.get(source_pdf.name, {})
        doc_id = sha256(target_pdf)[:16]
        reader = PdfReader(target_pdf)
        doc_record = {
            "doc_id": doc_id,
            "file_name": target_pdf.name,
            "title": source.get("title", target_pdf.stem),
            "category": source.get("category", "unknown"),
            "period": source.get("period", "unknown"),
            "publisher": source.get("publisher", "unknown"),
            "source_url": source.get("source_url", ""),
            "license_note": source.get("license_note", ""),
            "sha256": sha256(target_pdf),
            "page_count": len(reader.pages),
        }
        documents.append(doc_record)
        for page_no, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if not text:
                skipped_pages += 1
                continue
            reason = low_value_page_reason(page_no, text)
            if reason:
                filtered_pages += 1
                filtered_page_reasons[reason] = filtered_page_reasons.get(reason, 0) + 1
                continue
            page_id = f"{doc_id}-p{page_no:04d}"
            pages.append({**doc_record, "page_id": page_id, "page": page_no, "text": text})
            for position, chunk_text in enumerate(split_page(text, args.chunk_size, args.chunk_overlap), start=1):
                chunks.append({
                    **doc_record,
                    "chunk_id": f"{page_id}-c{position:02d}",
                    "page": page_no,
                    "chunk_position": position,
                    "text": chunk_text,
                })

    (metadata_dir / "pages.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in pages) + "\n", encoding="utf-8"
    )
    (metadata_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in chunks) + "\n", encoding="utf-8"
    )
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(args.source_dir),
        "raw_dir": str(raw_dir),
        "documents": documents,
        "document_count": len(documents),
        "page_record_count": len(pages),
        "chunk_count": len(chunks),
        "pages_without_extractable_text": skipped_pages,
        "pages_filtered_as_low_value": filtered_pages,
        "filtered_page_reasons": filtered_page_reasons,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }
    (metadata_dir / "corpus_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "document_count", "page_record_count", "chunk_count",
        "pages_without_extractable_text", "pages_filtered_as_low_value",
    )}, ensure_ascii=False, indent=2))
    print(f"Wrote: {metadata_dir / 'pages.jsonl'}")
    print(f"Wrote: {metadata_dir / 'chunks.jsonl'}")


if __name__ == "__main__":
    main()
