"""Retrieval facade."""

from typing import Dict, List


class Retriever:
    def __init__(self, vector_store) -> None:
        self.vector_store = vector_store

    def retrieve(self, question: str, limit: int = 4) -> List[Dict[str, object]]:
        return self.vector_store.query(question, limit=limit)
