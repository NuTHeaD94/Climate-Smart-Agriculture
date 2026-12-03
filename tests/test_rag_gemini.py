import asyncio
import logging
from types import SimpleNamespace

import pytest
from google import genai

from api import main as api_main
from rag.embeddings import GeminiEmbedder
from rag.rag_pipeline import RAGPipeline
from rag.vector_store import ChromaVectorStore


def _unit_test_vector():
    return [3.0, 4.0] + [0.0] * 382


def _install_fake_client(monkeypatch, embed_content):
    captured = {}

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            captured["api_key"] = api_key
            captured["http_options"] = http_options
            self.models = SimpleNamespace(embed_content=embed_content)

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "test-embedding-model")
    monkeypatch.setenv("GEMINI_EMBEDDING_DIMENSIONS", "384")
    return captured


def test_gemini_embedder_uses_compatible_document_and_query_tasks(monkeypatch):
    calls = []

    def embed_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=_unit_test_vector())]
        )

    captured = _install_fake_client(monkeypatch, embed_content)
    embedder = GeminiEmbedder()

    document_vectors = embedder.embed(["chunk one", "chunk two"])
    query_vectors = embedder.embed_query(["question text"])

    assert len(document_vectors) == 2
    assert len(query_vectors) == 1
    assert document_vectors[0][:2] == pytest.approx([0.6, 0.8])
    assert sum(value * value for value in query_vectors[0]) == pytest.approx(1.0)
    assert [call["contents"] for call in calls] == [
        "title: none | text: chunk one",
        "title: none | text: chunk two",
        "task: question answering | query: question text",
    ]
    assert all(call["model"] == "test-embedding-model" for call in calls)
    assert all(call["config"].output_dimensionality == 384 for call in calls)
    assert calls[0]["config"] is calls[2]["config"]
    assert captured["api_key"] == "test-gemini-key"
    assert captured["http_options"].timeout == 15_000
    assert captured["http_options"].retry_options.attempts == 2


def test_gemini_embedder_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is required"):
        GeminiEmbedder()


def test_gemini_embedder_validates_response_and_redacts_provider_error(
    monkeypatch, caplog
):
    def fail_request(**_kwargs):
        raise RuntimeError(
            "Authorization: Bearer provider-secret for private question"
        )

    _install_fake_client(monkeypatch, fail_request)
    embedder = GeminiEmbedder()

    with caplog.at_level(logging.ERROR, logger="rag.embeddings"):
        with pytest.raises(RuntimeError, match="Gemini embedding request failed"):
            embedder.embed_query(["private question"])

    assert "provider-secret" not in caplog.text
    assert "private question" not in caplog.text


def test_gemini_embedder_rejects_wrong_embedding_dimensions(monkeypatch):
    def embed_content(**_kwargs):
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 2.0])])

    _install_fake_client(monkeypatch, embed_content)
    embedder = GeminiEmbedder()

    with pytest.raises(RuntimeError, match="Gemini embedding request failed"):
        embedder.embed(["document"])


def test_rag_startup_fails_clearly_without_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(api_main, "_load_artifacts", lambda: None)
    monkeypatch.setattr(api_main, "_rag_pipeline", None)

    async def start_application():
        async with api_main.lifespan(api_main.app):
            pass

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is required"):
        asyncio.run(start_application())


def test_vector_store_reembedding_preserves_documents_and_metadata():
    original_documents = ["chunk one", "chunk two"]
    original_metadata = [
        {"source": "guide.pdf", "page": 1},
        {"source": "guide.pdf", "page": 2},
    ]

    class FakeCollection:
        def __init__(self):
            self.documents = list(original_documents)
            self.metadatas = [dict(item) for item in original_metadata]
            self.updated_ids = None
            self.updated_embeddings = None

        def get(self, include):
            assert include == ["documents"]
            return {
                "ids": ["chunk-1", "chunk-2"],
                "documents": self.documents,
                "metadatas": self.metadatas,
            }

        def update(self, ids, embeddings):
            self.updated_ids = ids
            self.updated_embeddings = embeddings

    class FakeEmbedder:
        def embed(self, texts):
            assert texts == original_documents
            return [[0.1] * 384, [0.2] * 384]

    collection = FakeCollection()
    store = ChromaVectorStore(None, "test_collection", FakeEmbedder())
    store._collection = collection

    assert store.reembed_existing() == 2
    assert collection.updated_ids == ["chunk-1", "chunk-2"]
    assert collection.updated_embeddings == [[0.1] * 384, [0.2] * 384]
    assert collection.documents == original_documents
    assert collection.metadatas == original_metadata


def test_vector_store_uses_query_specific_embedding():
    class FakeCollection:
        def count(self):
            return 1

        def query(self, query_embeddings, n_results, include):
            assert query_embeddings == [[0.5] * 384]
            assert n_results == 1
            return {
                "documents": [["retrieved text"]],
                "metadatas": [[{"source": "guide.pdf", "page": 3}]],
                "distances": [[0.1]],
            }

    class FakeEmbedder:
        def embed(self, _texts):
            raise AssertionError("Queries must use the query-specific prefix.")

        def embed_query(self, texts):
            assert texts == ["question"]
            return [[0.5] * 384]

    store = ChromaVectorStore(None, "test_collection", FakeEmbedder())
    store._collection = FakeCollection()

    assert store.query("question") == [
        {
            "text": "retrieved text",
            "source": "guide.pdf",
            "page": 3,
            "distance": 0.1,
        }
    ]


def test_rebuild_embeddings_uses_existing_chunks_without_reingesting(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    for name in ("a.pdf", "b.pdf"):
        (documents / name).touch()

    class FakeStore:
        def __init__(self):
            self.reembedded = False

        def count(self):
            return 2

        def sources(self):
            return ["a.pdf", "b.pdf"]

        def reembed_existing(self):
            self.reembedded = True
            return 2

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.store = FakeStore()
    pipeline.ingest_directory = lambda _directory: pytest.fail(
        "Existing chunks should be re-embedded, not re-ingested."
    )

    result = pipeline.rebuild_embeddings(documents)

    assert pipeline.store.reembedded
    assert result == {
        "documents_processed": 2,
        "chunks_added": 0,
        "chunks_reembedded": 2,
    }


def test_rebuild_embeddings_ingests_pdfs_when_collection_is_empty(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    for name in ("a.pdf", "b.pdf"):
        (documents / name).touch()

    class FakeStore:
        def count(self):
            return 0

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.store = FakeStore()
    pipeline.ingestion_directory = None

    def ingest_directory(directory):
        pipeline.ingestion_directory = directory
        return {"documents_processed": 2, "chunks_added": 35}

    pipeline.ingest_directory = ingest_directory

    assert pipeline.rebuild_embeddings(documents) == {
        "documents_processed": 2,
        "chunks_added": 35,
    }
    assert pipeline.ingestion_directory == documents
