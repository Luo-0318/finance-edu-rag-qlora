"""Build a local FAISS index from page-preserving RAG chunks."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise SystemExit("Missing RAG dependencies. Run: python -m pip install -r requirements-rag.txt") from exc


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=project_root / "rag_docs" / "metadata" / "chunks.jsonl")
    parser.add_argument("--index-dir", type=Path, default=project_root / "rag_docs" / "index")
    parser.add_argument("--model-name", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--device", default="cpu", help="Use cpu by default; cuda is optional.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    rows = read_jsonl(args.chunks)
    if not rows:
        raise SystemExit(f"No chunks found: {args.chunks}. Run prepare_rag_documents.py first.")
    texts = [row["text"] for row in rows]
    model = SentenceTransformer(args.model_name, device=args.device)
    embeddings = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)
    embeddings = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    args.index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.index_dir / "faiss.index"))
    (args.index_dir / "index_rows.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": args.model_name,
        "device": args.device,
        "chunk_source": str(args.chunks),
        "vector_count": int(index.ntotal),
        "embedding_dimension": int(embeddings.shape[1]),
        "similarity": "cosine similarity via L2-normalized vectors and inner product",
    }
    (args.index_dir / "index_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
