"""Ingest agricultural PDFs into the local ChromaDB collection."""

import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from rag.rag_pipeline import RAGPipeline


def main() -> int:
    try:
        result = RAGPipeline(PROJECT_ROOT).rebuild_embeddings(
            PROJECT_ROOT / "knowledge_base" / "documents"
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    chunks_reembedded = result.get("chunks_reembedded", 0)
    if chunks_reembedded:
        print(
            f"Processed {result['documents_processed']} document(s); "
            f"regenerated embeddings for {chunks_reembedded} existing chunk(s)."
        )
    else:
        print(
            f"Processed {result['documents_processed']} document(s); "
            f"added {result['chunks_added']} new chunk(s)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
