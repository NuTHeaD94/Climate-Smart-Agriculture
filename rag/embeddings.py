"""Gemini Embedding 2 client for document and query vectors."""

import logging
import math
import os
import time
from typing import List

from .memory_diagnostics import log_cgroup_memory
from .safe_logging import log_exception_safely

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-embedding-2"
DEFAULT_DIMENSIONS = 384
REQUEST_TIMEOUT_MS = 15_000
RETRY_ATTEMPTS = 2


class GeminiEmbedder:
    """Create normalized Gemini embeddings without loading a local model."""

    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is required to start the RAG embedding service."
            )

        self.model_name = os.getenv(
            "GEMINI_EMBEDDING_MODEL", DEFAULT_MODEL
        ).strip()
        if not self.model_name:
            raise RuntimeError("GEMINI_EMBEDDING_MODEL must not be empty.")

        try:
            self.dimensions = int(
                os.getenv(
                    "GEMINI_EMBEDDING_DIMENSIONS",
                    str(DEFAULT_DIMENSIONS),
                )
            )
        except ValueError:
            raise RuntimeError(
                "GEMINI_EMBEDDING_DIMENSIONS must be an integer."
            ) from None
        if not 128 <= self.dimensions <= 3072:
            raise RuntimeError(
                "GEMINI_EMBEDDING_DIMENSIONS must be between 128 and 3072."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise RuntimeError(
                "Gemini embeddings require the 'google-genai' package."
            ) from None

        retry_options = types.HttpRetryOptions(
            attempts=RETRY_ATTEMPTS,
            initial_delay=0.25,
            max_delay=0.5,
            exp_base=2.0,
            jitter=0.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        )
        try:
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=REQUEST_TIMEOUT_MS,
                    retry_options=retry_options,
                ),
            )
        except Exception as exc:
            log_exception_safely(
                logger,
                "Failed to initialize the Gemini embedding client.",
                exc,
            )
            raise RuntimeError(
                "Could not initialize the Gemini embedding client."
            ) from None
        self._config = types.EmbedContentConfig(
            output_dimensionality=self.dimensions
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed document texts; preserves the existing embed(texts) contract."""
        return self._embed_texts(texts, is_query=False)

    def embed_query(self, texts: List[str]) -> List[List[float]]:
        """Embed retrieval queries with Gemini's question-answering prefix."""
        return self._embed_texts(texts, is_query=True)

    def _embed_texts(
        self, texts: List[str], *, is_query: bool
    ) -> List[List[float]]:
        if not texts:
            return []

        started = time.perf_counter()
        phase = (
            "gemini_embedding_query"
            if is_query
            else "gemini_embedding_documents"
        )
        log_cgroup_memory(f"{phase}_before", 0.0)
        try:
            vectors = [self._embed_one(text, is_query=is_query) for text in texts]
        except Exception as exc:
            log_exception_safely(
                logger,
                f"Gemini embedding failed for {len(texts)} text(s).",
                exc,
            )
            raise RuntimeError("Gemini embedding request failed.") from None
        finally:
            log_cgroup_memory(
                f"{phase}_after",
                time.perf_counter() - started,
            )

        logger.info(
            "Generated %d Gemini embedding(s) with %d dimensions in %.2fs.",
            len(vectors),
            self.dimensions,
            time.perf_counter() - started,
        )
        return vectors

    def _embed_one(self, text: str, *, is_query: bool) -> List[float]:
        if is_query:
            contents = f"task: question answering | query: {text}"
        else:
            contents = f"title: none | text: {text}"

        response = self._client.models.embed_content(
            model=self.model_name,
            contents=contents,
            config=self._config,
        )
        embeddings = getattr(response, "embeddings", None)
        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise ValueError("Gemini returned an unexpected embedding count.")

        values = getattr(embeddings[0], "values", None)
        if (
            not isinstance(values, (list, tuple))
            or len(values) != self.dimensions
        ):
            raise ValueError("Gemini returned an unexpected embedding dimension.")
        vector = [float(value) for value in values]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Gemini returned non-finite embedding values.")

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            raise ValueError("Gemini returned a zero-length embedding.")
        return [value / norm for value in vector]
