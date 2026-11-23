"""Local RAG retrieval interface and placeholders using ChromaDB."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol
from pydantic import BaseModel, Field


class RetrievedDocument(BaseModel):
    """Document snippet retrieved from RAG store."""
    doc_id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    score: Optional[float] = None


class RAGRetrieverInterface(Protocol):
    """Interface for local semantic retrieval over factory SOPs, past cases, and disruption logs."""

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDocument]:
        """Retrieve relevant context snippets for a query."""
        ...

    def ingest_documents(self, documents: List[Dict[str, Any]]) -> int:
        """Ingest factory documentation and historical cases."""
        ...


class ChromaRAGPlaceholder:
    """Local ChromaDB retriever placeholder for factory procedures and past recovery actions."""

    def __init__(self, persist_dir: Path):
        self.persist_dir = Path(persist_dir)
        self._documents: List[RetrievedDocument] = []

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDocument]:
        """Placeholder semantic retrieval (returns matching documents or illustrative guidance)."""
        # Milestone 1: Non-embedding fallback / illustrative retrieval
        return self._documents[:top_k]

    def ingest_documents(self, documents: List[Dict[str, Any]]) -> int:
        """Register documents in local memory store."""
        count = 0
        for doc in documents:
            self._documents.append(
                RetrievedDocument(
                    doc_id=doc.get("id", f"doc-{len(self._documents)+1}"),
                    content=doc.get("content", ""),
                    metadata=doc.get("metadata", {}),
                )
            )
            count += 1
        return count
