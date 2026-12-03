"""Persistent ChromaDB storage for document chunks."""

import hashlib
import logging
from pathlib import Path
import threading
import time
from typing import Dict, List

from .memory_diagnostics import log_cgroup_memory
from .safe_logging import log_exception_safely

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    def __init__(self, path: Path, collection_name: str, embedder) -> None:
        self.path = path
        self.collection_name = collection_name
        self.embedder = embedder
        self._collection = None
        self._collection_lock = threading.Lock()

    def _get_collection(self):
        if self._collection is None:
            with self._collection_lock:
                if self._collection is None:
                    try:
                        import chromadb
                    except ImportError as exc:
                        log_exception_safely(
                            logger,
                            "ChromaDB is unavailable.",
                            exc,
                        )
                        raise RuntimeError(
                            "Vector storage requires the 'chromadb' package."
                        ) from None
                    try:
                        self.path.mkdir(parents=True, exist_ok=True)
                        client = chromadb.PersistentClient(path=str(self.path))
                        self._collection = client.get_or_create_collection(
                            name=self.collection_name,
                            metadata={"hnsw:space": "cosine"},
                        )
                    except Exception as exc:
                        log_exception_safely(
                            logger,
                            "Could not initialize ChromaDB.",
                            exc,
                        )
                        raise RuntimeError("Could not initialize ChromaDB.") from None
        return self._collection

    @staticmethod
    def _document_id(source: str, page: object, text: str) -> str:
        value = f"{source}:{page}:{text}".encode("utf-8")
        return hashlib.sha256(value).hexdigest()

    def upsert_chunks(self, chunks: List[Dict[str, object]]) -> int:
        if not chunks:
            return 0
        collection = self._get_collection()
        texts = [str(chunk["text"]) for chunk in chunks]
        ids = [
            self._document_id(str(chunk["source"]), chunk["page"], text)
            for chunk, text in zip(chunks, texts)
        ]
        existing = collection.get(ids=ids, include=[])
        existing_ids = set(existing.get("ids", []))
        new_items = [
            (chunk, text, item_id)
            for chunk, text, item_id in zip(chunks, texts, ids)
            if item_id not in existing_ids
        ]
        if not new_items:
            return 0
        new_chunks, new_texts, new_ids = zip(*new_items)
        collection.add(
            ids=list(new_ids),
            documents=list(new_texts),
            embeddings=self.embedder.embed(list(new_texts)),
            metadatas=[
                {"source": str(chunk["source"]), "page": int(chunk["page"])}
                for chunk in new_chunks
            ],
        )
        return len(new_items)

    def reembed_existing(self) -> int:
        """Replace only stored vectors, preserving chunk IDs, text, and metadata."""
        collection = self._get_collection()
        try:
            records = collection.get(include=["documents"])
        except Exception as exc:
            log_exception_safely(
                logger,
                "Could not read the existing ChromaDB chunks.",
                exc,
            )
            raise RuntimeError(
                "Could not read the existing ChromaDB chunks."
            ) from None
        ids = records.get("ids", [])
        if not ids:
            return 0

        documents = records.get("documents") or []
        if len(documents) != len(ids):
            raise RuntimeError("ChromaDB returned incomplete document records.")

        embeddings = self.embedder.embed([str(document) for document in documents])
        if len(embeddings) != len(ids):
            raise RuntimeError("The embedding provider returned an invalid result.")
        try:
            collection.update(ids=ids, embeddings=embeddings)
        except Exception as exc:
            log_exception_safely(
                logger,
                "Could not replace the ChromaDB embeddings.",
                exc,
            )
            raise RuntimeError(
                "Could not replace the ChromaDB embeddings."
            ) from None

        logger.info("Regenerated embeddings for %d existing chunk(s).", len(ids))
        return len(ids)

    def remove_sources(self, sources: List[str]) -> int:
        """Remove all chunks belonging to the supplied document names."""
        if not sources:
            return 0
        collection = self._get_collection()
        existing = collection.get(
            where={"source": {"$in": sources}},
            include=[],
        )
        ids = existing.get("ids", [])
        if ids:
            collection.delete(ids=ids)
        return len(ids)

    def sources(self) -> List[str]:
        """Return distinct document names currently indexed."""
        metadata = self._get_collection().get(include=["metadatas"]).get(
            "metadatas", []
        )
        return sorted(
            {
                str(item["source"])
                for item in metadata
                if item and item.get("source")
            }
        )

    def query(self, question: str, limit: int = 4) -> List[Dict[str, object]]:
        if not question.strip():
            return []
        try:
            collection = self._get_collection()
            available = collection.count()
        except Exception as exc:
            log_exception_safely(
                logger,
                "Failed to open or count the ChromaDB collection.",
                exc,
            )
            raise
        if available == 0:
            return []
        query_embeddings = self.embedder.embed_query([question])
        started = time.perf_counter()
        log_cgroup_memory("chroma_retrieval_before", 0.0)
        try:
            result = collection.query(
                query_embeddings=query_embeddings,
                n_results=min(max(1, limit), available),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            log_exception_safely(
                logger,
                "ChromaDB similarity retrieval failed.",
                exc,
            )
            raise
        finally:
            log_cgroup_memory(
                "chroma_retrieval_after",
                time.perf_counter() - started,
            )
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        logger.info(
            "ChromaDB returned %d chunk(s) in %.2fs.",
            len(documents),
            time.perf_counter() - started,
        )
        return [
            {
                "text": text,
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page"),
                "distance": distance,
            }
            for text, metadata, distance in zip(documents, metadatas, distances)
        ]

    def count(self) -> int:
        return int(self._get_collection().count())
