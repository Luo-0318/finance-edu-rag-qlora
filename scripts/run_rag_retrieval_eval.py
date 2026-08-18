"""Batch-evaluate whether the RAG retriever finds the intended PDF evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from query_rag import read_jsonl, retrieve_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def is_expected_page(row: dict, expected_file: str, expected_pages: list[int], tolerance: int) -> bool:
    return row["file_name"] == expected_file and any(
        abs(int(row["page"]) - int(expected_page)) <= tolerance for expected_page in expected_pages
    )


def rank_or_none(results: list[dict], predicate) -> int | None:
    for result in results:
        if predicate(result["row"]):
            return int(result["rank"])
    return None


def metric_block(rows: list[dict]) -> dict:
    total = len(rows)
    if not total:
        return {"cases": 0}
    output = {"cases": total}
    for k in (1, 3):
        output[f"document_recall_at_{k}"] = round(
            sum(row["document_hit_rank"] is not None and row["document_hit_rank"] <= k for row in rows) / total,
            4,
        )
        output[f"page_recall_at_{k}"] = round(
            sum(row["page_hit_rank"] is not None and row["page_hit_rank"] <= k for row in rows) / total,
            4,
        )
    output["error_types"] = dict(sorted(Counter(row["error_type"] for row in rows).items()))
    return output


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=project_root / "data" / "eval" / "rag_retrieval_eval_v1.jsonl",
    )
    parser.add_argument("--index-dir", type=Path, default=project_root / "rag_docs" / "index_filtered")
    parser.add_argument("--output-dir", type=Path, default=project_root / "rag_docs" / "eval_results")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--page-tolerance", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.top_k < 3:
        raise SystemExit("top-k must be at least 3 so Recall@3 can be measured.")
    if not args.eval_file.exists():
        raise SystemExit(f"Evaluation file not found: {args.eval_file}")
    metadata_path = args.index_dir / "index_metadata.json"
    if not metadata_path.exists():
        raise SystemExit(f"Index not found: {args.index_dir}")

    all_cases = read_jsonl(args.eval_file)
    cases = [case for case in all_cases if args.split == "all" or case.get("split") == args.split]
    required = {"id", "split", "category", "question", "expected_file", "expected_pages"}
    for case in cases:
        missing = required.difference(case)
        if missing:
            raise SystemExit(f"Invalid evaluation case {case.get('id', '<unknown>')}: missing {sorted(missing)}")
    if not cases:
        raise SystemExit(f"No cases selected for split: {args.split}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    rows = read_jsonl(args.index_dir / "index_rows.jsonl")
    index = faiss.read_index(str(args.index_dir / "faiss.index"))
    model = SentenceTransformer(metadata["embedding_model"], device=args.device)

    detail_rows: list[dict] = []
    for position, case in enumerate(cases, start=1):
        vector = np.asarray(
            model.encode([case["question"]], normalize_embeddings=True, convert_to_numpy=True), dtype="float32"
        )[0]
        files, domestic_preference, fields, results = retrieve_rows(
            rows, index, vector, case["question"], args.top_k
        )
        expected_file = case["expected_file"]
        expected_pages = [int(page) for page in case["expected_pages"]]
        document_hit_rank = rank_or_none(results, lambda row: row["file_name"] == expected_file)
        page_hit_rank = rank_or_none(
            results,
            lambda row: is_expected_page(row, expected_file, expected_pages, args.page_tolerance),
        )
        error_type = "hit" if page_hit_rank else (
            "wrong_document" if not document_hit_rank else "wrong_page_or_passage"
        )
        retrieved = []
        for result in results:
            row = result["row"]
            retrieved.append({
                "rank": result["rank"],
                "file_name": row["file_name"],
                "title": row["title"],
                "page": row["page"],
                "chunk_id": row["chunk_id"],
                "semantic_score": round(result["semantic_score"], 6),
                "ranking_score": round(result["ranking_score"], 6),
                "context": result["context"],
                "text_preview": row["text"][:360],
            })
        detail_rows.append({
            **case,
            "retrieval_document_scope": sorted(files) if files else "all_indexed_pdfs",
            "domestic_evidence_preference": domestic_preference,
            "structured_field_boosts": list(fields),
            "document_hit_rank": document_hit_rank,
            "page_hit_rank": page_hit_rank,
            "error_type": error_type,
            "retrieved": retrieved,
        })
        print(f"[{position}/{len(cases)}] {case['id']}: {error_type}")

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in detail_rows:
        by_category[row["category"]].append(row)
    created_at = datetime.now(timezone.utc)
    run_id = created_at.strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / f"rag_retrieval_{args.split}_{run_id}_details.jsonl"
    summary_path = args.output_dir / f"rag_retrieval_{args.split}_{run_id}_summary.json"
    write_jsonl(details_path, detail_rows)
    summary = {
        "created_at": created_at.isoformat(),
        "evaluation_file": str(args.eval_file),
        "index_dir": str(args.index_dir),
        "embedding_model": metadata["embedding_model"],
        "split": args.split,
        "top_k": args.top_k,
        "page_tolerance": args.page_tolerance,
        "overall": metric_block(detail_rows),
        "by_category": {category: metric_block(group) for category, group in sorted(by_category.items())},
        "details_file": str(details_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote details: {details_path}")
    print(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
