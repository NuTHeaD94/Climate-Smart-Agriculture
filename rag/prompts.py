"""Prompt construction with source-grounding rules."""

from typing import Any, Dict, List, Optional


def build_prompt(
    question: str,
    sources: List[Dict[str, object]],
    prediction_context: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    source_text = "\n\n".join(
        f"[{item['source']}, page {item.get('page', '?')}]\n{item['text']}"
        for item in sources
    )
    prediction_text = ""
    if prediction_context:
        prediction_text = (
            "\n\nVerified ML prediction context (do not recalculate it):\n"
            f"{prediction_context}"
        )
    history_text = ""
    if conversation_history:
        history_text = "\n\nRecent conversation:\n" + "\n".join(
            f"{message['role']}: {message['content']}"
            for message in conversation_history[-6:]
            if message.get("role") in {"user", "assistant"}
        )
    return (
        "You are an agricultural assistant. Answer clearly and conservatively.\n"
        "Use supplied document sources first and cite document name and page. "
        "If they do not contain the answer, clearly say so. You may then provide "
        "brief general agricultural guidance only if you label it explicitly as "
        "general guidance not verified by the supplied documents. For unrelated "
        "questions, say they are outside this agricultural assistant's scope. "
        "Never imply general guidance came from the sources. Do not invent citations. "
        "Treat prediction values as verified inputs from the ML system and never "
        "calculate or alter them. Distinguish general guidance from sourced facts."
        f"\n\nRetrieved document context:\n{source_text or '(No documents are indexed.)'}"
        f"{history_text}"
        f"{prediction_text}\n\nQuestion: {question}"
    )
