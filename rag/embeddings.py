"""Local Sentence Transformers embeddings."""

from typing import List


class LocalEmbedder:
    """Lazy-loaded local embedding model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Local embeddings require the 'sentence-transformers' package."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._get_model().encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()
