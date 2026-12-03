import asyncio
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import openai
import pytest

from api import main as api_main
from rag.embeddings import LocalEmbedder
from rag.llm_client import LLMClient
from rag.vector_store import ChromaVectorStore


def test_rag_chat_offloads_work_preserves_response_and_limits_concurrency(monkeypatch):
    chat_started = threading.Event()
    release_chat = threading.Event()
    calls = []
    chat_arguments = []
    active_lock = threading.Lock()
    active_operations = 0
    max_active_operations = 0

    def enter_operation(name):
        nonlocal active_operations, max_active_operations
        with active_lock:
            active_operations += 1
            max_active_operations = max(max_active_operations, active_operations)
            calls.append(name)

    def exit_operation():
        nonlocal active_operations
        with active_lock:
            active_operations -= 1

    class FakePipeline:
        def chat(
            self,
            question,
            prediction_context=None,
            conversation_history=None,
            limit=4,
        ):
            enter_operation("chat")
            chat_arguments.append(
                (question, prediction_context, conversation_history, limit)
            )
            chat_started.set()
            try:
                if not release_chat.wait(timeout=3):
                    raise TimeoutError("Test did not release the fake RAG request.")
                return {
                    "answer": "Grounded answer",
                    "sources": [
                        {"source": "guide.pdf", "page": 2, "distance": 0.12}
                    ],
                }
            finally:
                exit_operation()

        def count(self):
            enter_operation("health")
            try:
                return 35
            finally:
                exit_operation()

        def ingest_directory(self, directory):
            enter_operation("ingestion")
            try:
                return {"documents_processed": 6, "chunks_added": 0}
            finally:
                exit_operation()

    pipeline = FakePipeline()
    monkeypatch.setattr(api_main, "_get_rag_pipeline", lambda: pipeline)

    async def exercise_requests():
        transport = httpx.ASGITransport(app=api_main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            chat_task = asyncio.create_task(
                client.post(
                    "/api/v1/rag/chat",
                    json={
                        "question": "How does rainfall affect rice?",
                        "prediction_context": {"yield": 4.2},
                        "conversation_history": [
                            {"role": "user", "content": "Previous question"}
                        ],
                        "top_k": 3,
                    },
                )
            )
            started = await asyncio.get_running_loop().run_in_executor(
                None, chat_started.wait, 1
            )
            assert started

            rag_health_task = asyncio.create_task(
                client.get("/api/v1/rag/health")
            )
            ingestion_task = asyncio.create_task(
                client.post("/api/v1/rag/ingest")
            )
            health_response = await asyncio.wait_for(
                client.get("/api/v1/health"), timeout=1
            )
            assert health_response.status_code == 200

            busy_response = await client.post(
                "/api/v1/rag/chat",
                json={"question": "Another question"},
            )
            assert busy_response.status_code == 503
            assert busy_response.headers["retry-after"] == "5"

            release_chat.set()
            return await asyncio.wait_for(
                asyncio.gather(chat_task, rag_health_task, ingestion_task),
                timeout=2,
            )

    try:
        response, rag_health_response, ingestion_response = asyncio.run(
            exercise_requests()
        )
    finally:
        release_chat.set()

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Grounded answer",
        "sources": [{"source": "guide.pdf", "page": 2, "distance": 0.12}],
        "retrieved_chunks": 1,
    }
    assert calls[0] == "chat"
    assert set(calls[1:]) == {"health", "ingestion"}
    assert max_active_operations == 1
    assert chat_arguments == [
        (
            "How does rainfall affect rice?",
            {"yield": 4.2},
            [{"role": "user", "content": "Previous question"}],
            3,
        )
    ]
    assert rag_health_response.status_code == 200
    assert rag_health_response.json() == {
        "status": "healthy",
        "chunks": 35,
        "detail": None,
    }
    assert ingestion_response.status_code == 200
    assert ingestion_response.json() == {
        "documents_processed": 6,
        "chunks_added": 0,
    }


def test_llm_client_uses_bounded_timeout_and_no_retries(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.example/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "18")
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content="Provider answer")
                            )
                        ]
                    )
                )
            )

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)

    assert LLMClient().generate("A test prompt") == "Provider answer"
    assert captured["timeout"] == 18
    assert captured["max_retries"] == 0
    assert captured["base_url"] == "https://provider.example/v1"
    assert captured["api_key"] == "test-key"


def test_llm_provider_failure_is_logged_and_wrapped(monkeypatch, caplog):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    class FailingOpenAI:
        def __init__(self, **_):
            def fail_request(**_):
                raise TimeoutError("Authorization: Bearer provider-secret")

            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=fail_request)
            )

    monkeypatch.setattr(openai, "OpenAI", FailingOpenAI)

    with caplog.at_level(logging.ERROR, logger="rag.llm_client"):
        with pytest.raises(RuntimeError, match="LLM request failed"):
            LLMClient().generate("A test prompt")

    assert "LLM request failed after" in caplog.text
    assert "TimeoutError traceback:" in caplog.text
    assert "provider-secret" not in caplog.text


def test_rag_chat_maps_provider_runtime_error_to_503(monkeypatch, caplog):
    class FailingPipeline:
        calls = 0

        def chat(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Authorization: Bearer provider-secret")
            return {"answer": "Recovered", "sources": []}

    pipeline = FailingPipeline()
    monkeypatch.setattr(api_main, "_get_rag_pipeline", lambda: pipeline)

    async def request_chat():
        transport = httpx.ASGITransport(app=api_main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            failed_response = await client.post(
                "/api/v1/rag/chat",
                json={"question": "Test provider error"},
            )
            recovered_response = await client.post(
                "/api/v1/rag/chat",
                json={"question": "Retry after provider error"},
            )
            return failed_response, recovered_response

    with caplog.at_level(logging.ERROR, logger="api"):
        response, recovered_response = asyncio.run(request_chat())

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG processing failed. Please retry."
    assert "RAG chat failed after" in caplog.text
    assert "provider-secret" not in caplog.text
    assert recovered_response.status_code == 200
    assert recovered_response.json()["answer"] == "Recovered"


def test_embedder_lazy_model_initialization_is_thread_safe(monkeypatch):
    constructor_calls = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            return [[1.0] for _ in texts]

    def create_model(name):
        constructor_calls.append(name)
        time.sleep(0.02)
        return FakeModel()

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=create_model),
    )
    embedder = LocalEmbedder("test-model")

    with ThreadPoolExecutor(max_workers=8) as executor:
        models = list(executor.map(lambda _: embedder._get_model(), range(16)))

    assert constructor_calls == ["test-model"]
    assert all(model is models[0] for model in models)


def test_chroma_collection_initialization_is_thread_safe(monkeypatch, tmp_path):
    client_calls = []
    collection_calls = []
    collection = object()

    class FakeClient:
        def __init__(self, path):
            client_calls.append(path)
            time.sleep(0.02)

        def get_or_create_collection(self, name, metadata):
            collection_calls.append((name, metadata))
            return collection

    monkeypatch.setitem(
        sys.modules,
        "chromadb",
        SimpleNamespace(PersistentClient=FakeClient),
    )
    store = ChromaVectorStore(tmp_path / "vector_db", "test_collection", object())

    with ThreadPoolExecutor(max_workers=8) as executor:
        collections = list(
            executor.map(lambda _: store._get_collection(), range(16))
        )

    assert len(client_calls) == 1
    assert collection_calls == [
        ("test_collection", {"hnsw:space": "cosine"})
    ]
    assert all(item is collection for item in collections)
