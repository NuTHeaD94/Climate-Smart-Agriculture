"""Deterministic character-based text chunking."""

from typing import Dict, List


def split_pages(
    pages: List[Dict[str, object]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> List[Dict[str, object]]:
    """Split page text while retaining document and page metadata."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller.")

    chunks: List[Dict[str, object]] = []
    for page in pages:
        text = str(page["text"]).strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "source": page["source"],
                        "page": page["page"],
                    }
                )
            if end == len(text):
                break
            start = end - overlap
    return chunks
