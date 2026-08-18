"""Create a filtered RAG corpus from existing extracted PDF metadata.

This avoids re-reading every PDF with pypdf. The original pages.jsonl and
chunks.jsonl are retained; filtered copies are written beside them.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def low_value_page_reason(page_no: int, text: str) -> str | None:
    compact = re.sub(r"\s+", "", text).lower()
    markers = (
        "目录", "contents", "编写组", "编写人员", "指导小组", "编辑委员会",
        "总纂", "主编", "责任编辑", "出版发行", "版权声明", "版权页", "图书在版编目",
    )
    if any(marker in compact for marker in markers):
        return "front_matter_marker"
    if page_no <= 5 and len(compact) < 260:
        return "short_front_matter"
    return None


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, default=project_root / "rag_docs" / "metadata")
    args = parser.parse_args()

    pages_path = args.metadata_dir / "pages.jsonl"
    chunks_path = args.metadata_dir / "chunks.jsonl"
    if not pages_path.exists() or not chunks_path.exists():
        raise SystemExit("Missing extracted metadata. Run prepare_rag_documents.py once first.")

    pages = read_jsonl(pages_path)
    chunks = read_jsonl(chunks_path)
    kept_pages: list[dict] = []
    reasons: dict[str, int] = {}
    keep_keys: set[tuple[str, int]] = set()
    for row in pages:
        reason = low_value_page_reason(int(row["page"]), row["text"])
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        kept_pages.append(row)
        keep_keys.add((row["doc_id"], int(row["page"])))

    kept_chunks = [
        row for row in chunks if (row["doc_id"], int(row["page"])) in keep_keys
    ]
    filtered_pages_path = args.metadata_dir / "pages_filtered.jsonl"
    filtered_chunks_path = args.metadata_dir / "chunks_filtered.jsonl"
    write_jsonl(filtered_pages_path, kept_pages)
    write_jsonl(filtered_chunks_path, kept_chunks)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_pages": len(pages),
        "source_chunks": len(chunks),
        "kept_pages": len(kept_pages),
        "kept_chunks": len(kept_chunks),
        "filtered_pages": len(pages) - len(kept_pages),
        "filtered_page_reasons": reasons,
        "input_pages": str(pages_path),
        "input_chunks": str(chunks_path),
        "output_pages": str(filtered_pages_path),
        "output_chunks": str(filtered_chunks_path),
    }
    (args.metadata_dir / "filter_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
