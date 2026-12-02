from pathlib import Path

import pytest

from rag.prompts import build_prompt
from rag.rag_pipeline import RAGPipeline
from rag.text_splitter import split_pages


def test_split_pages_preserves_source_metadata():
    chunks = split_pages(
        [{"text": "a" * 25, "source": "guide.pdf", "page": 3}],
        chunk_size=10,
        overlap=2,
    )
    assert chunks
    assert all(chunk["source"] == "guide.pdf" for chunk in chunks)
    assert all(chunk["page"] == 3 for chunk in chunks)


def test_split_pages_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_pages([{"text": "text", "source": "x.pdf", "page": 1}], 10, 10)


def test_prompt_includes_sources_and_prediction_context():
    prompt = build_prompt(
        "Why is yield low?",
        [{"text": "Rainfall affects rice.", "source": "guide.pdf", "page": 4}],
        {"predicted_yield": 12.5},
    )
    assert "[guide.pdf, page 4]" in prompt
    assert "12.5" in prompt
    assert "never calculate or alter" in prompt


def test_prompt_includes_recent_conversation():
    prompt = build_prompt(
        "What about wheat?",
        [],
        conversation_history=[
            {"role": "user", "content": "Explain drought risk for rice."},
            {"role": "assistant", "content": "The retrieved sources discuss rice."},
        ],
    )
    assert "Explain drought risk for rice." in prompt
    assert "What about wheat?" in prompt


def test_pipeline_uses_history_for_retrieval_and_sends_context_to_llm():
    pipeline = RAGPipeline.__new__(RAGPipeline)

    class FakeRetriever:
        question = None

        def retrieve(self, question, limit):
            self.question = question
            return [{"text": "source text", "source": "guide.pdf", "page": 2}]

    class FakeLLM:
        prompt = None

        def generate(self, prompt):
            self.prompt = prompt
            return "grounded answer"

    pipeline.retriever = FakeRetriever()
    pipeline.llm = FakeLLM()
    result = pipeline.chat(
        "What about wheat?",
        conversation_history=[
            {"role": "user", "content": "Discuss drought risk."}
        ],
    )

    assert pipeline.retriever.question == "Discuss drought risk. What about wheat?"
    assert "source text" in pipeline.llm.prompt
    assert result["answer"] == "grounded answer"
    assert result["sources"][0]["source"] == "guide.pdf"
