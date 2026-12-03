"""End-to-end RAG orchestration."""

from pathlib import Path
import logging
import time
from typing import Any, Dict, Optional

from .document_loader import load_pdf
from .embeddings import LocalEmbedder
from .llm_client import LLMClient
from .prompts import build_prompt
from .retriever import Retriever
from .safe_logging import log_exception_safely
from .text_splitter import split_pages
from .vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, project_root: Path) -> None:
        import os

        model_name = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        store = ChromaVectorStore(
            project_root / "vector_db",
            os.getenv("CHROMA_COLLECTION", "agriculture_knowledge"),
            LocalEmbedder(model_name),
        )
        self.store = store
        self.retriever = Retriever(store)
        self.llm = LLMClient()

    def ingest_directory(self, directory: Path) -> Dict[str, int]:
        if not directory.exists():
            raise FileNotFoundError(f"Knowledge directory not found: {directory}")
        files = sorted(directory.glob("*.pdf"))
        if not files:
            raise FileNotFoundError(f"No PDF documents found in {directory}")
        current_sources = {path.name for path in files}
        stale_sources = [
            source
            for source in self.store.sources()
            if source not in current_sources
        ]
        self.store.remove_sources(stale_sources)
        processed = 0
        chunks_added = 0
        for path in files:
            pages = load_pdf(path)
            chunks = split_pages(pages)
            if chunks:
                chunks_added += self.store.upsert_chunks(chunks)
                processed += 1
        return {"documents_processed": processed, "chunks_added": chunks_added}

    def chat(
        self,
        question: str,
        prediction_context: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[list[Dict[str, str]]] = None,
        limit: int = 4,
    ) -> Dict[str, object]:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        history = conversation_history or []
        prior_user_questions = [
            item["content"]
            for item in history[-6:]
            if item.get("role") == "user" and item.get("content")
        ]
        retrieval_query = " ".join(prior_user_questions[-2:] + [question])
        started = time.monotonic()
        try:
            sources = self.retriever.retrieve(retrieval_query, limit=limit)
        except Exception as exc:
            log_exception_safely(logger, "RAG retrieval failed.", exc)
            raise
        retrieval_seconds = time.monotonic() - started
        logger.info(
            "RAG retrieval returned %d chunk(s) in %.2fs.",
            len(sources),
            retrieval_seconds,
        )
        prompt = build_prompt(
            question,
            sources,
            prediction_context,
            conversation_history=history,
        )
        started = time.monotonic()
        answer = self.llm.generate(prompt)
        logger.info("RAG generation completed in %.2fs", time.monotonic() - started)
        return {"answer": answer, "sources": sources}

    def count(self) -> int:
        return self.store.count()
