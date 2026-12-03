"""Local Sentence Transformers embeddings."""

import logging
import threading
import time
from typing import List

from .memory_diagnostics import log_cgroup_memory
from .safe_logging import log_exception_safely

logger = logging.getLogger(__name__)


class LocalEmbedder:
    """Lazy-loaded local embedding model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._model_lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    started = time.perf_counter()
                    log_cgroup_memory("embedding_model_init_before", 0.0)
                    try:
                        try:
                            from sentence_transformers import SentenceTransformer
                        except ImportError:
                            raise RuntimeError(
                                "Local embeddings require the 'sentence-transformers' package."
                            ) from None
                        self._model = SentenceTransformer(self.model_name)
                    except Exception as exc:
                        log_exception_safely(
                            logger,
                            "Failed to initialize the sentence embedding model.",
                            exc,
                        )
                        raise
                    finally:
                        log_cgroup_memory(
                            "embedding_model_init_after",
                            time.perf_counter() - started,
                        )
                    logger.info(
                        "Loaded the sentence embedding model in %.2fs.",
                        time.perf_counter() - started,
                    )
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        started = time.perf_counter()
        log_cgroup_memory("embedding_inference_before", 0.0)
        try:
            vectors = model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            result = vectors.tolist()
        except Exception as exc:
            log_exception_safely(
                logger,
                f"Embedding generation failed for {len(texts)} text(s).",
                exc,
            )
            raise
        finally:
            log_cgroup_memory(
                "embedding_inference_after",
                time.perf_counter() - started,
            )
        logger.info(
            "Generated %d embedding(s) in %.2fs.",
            len(texts),
            time.perf_counter() - started,
        )
        return result
