"""Operational RAG retrieval tools callable by CLI, Python scripts, and future LLM agents."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.rag.models import RAGCollectionStatus, RetrievalResult
from src.rag.retriever import RAGRetriever
from src.rag.store import ChromaStoreManager

_DEFAULT_STORE: Optional[ChromaStoreManager] = None
_DEFAULT_RETRIEVER: Optional[RAGRetriever] = None


def get_default_retriever(persist_dir: str | Path = "data/chroma_db") -> RAGRetriever:
    """Return a singleton instance of the default RAG retriever."""
    global _DEFAULT_STORE, _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None or _DEFAULT_STORE is None or str(_DEFAULT_STORE.persist_dir) != str(Path(persist_dir).resolve()):
        _DEFAULT_STORE = ChromaStoreManager(persist_dir=persist_dir)
        _DEFAULT_RETRIEVER = RAGRetriever(store_manager=_DEFAULT_STORE)
    return _DEFAULT_RETRIEVER


def retrieve_planning_documents(
    query: str,
    top_k: int = 5,
    filters: Optional[Dict[str, Any]] = None,
    relevance_threshold: Optional[float] = None,
    persist_dir: str | Path = "data/chroma_db",
) -> RetrievalResult:
    """Retrieve procedural documents, SOPs, and policies relevant to production planning.

    Parameters:
        query: Natural language query detailing the planning issue or policy question.
        top_k: Maximum number of ranked passages to return (default: 5).
        filters: Optional metadata filters (e.g., {"is_synthetic": True}).
        relevance_threshold: Minimum similarity cutoff score between 0.0 and 1.0.
        persist_dir: Location of the persistent ChromaDB directory.

    Returns:
        RetrievalResult containing ranked text passages with full provenance.
    """
    retriever = get_default_retriever(persist_dir=persist_dir)
    return retriever.retrieve(query=query, top_k=top_k, filters=filters, relevance_threshold=relevance_threshold)


def retrieve_machine_procedures(
    machine_id: str,
    query: Optional[str] = None,
    top_k: int = 5,
    persist_dir: str | Path = "data/chroma_db",
) -> RetrievalResult:
    """Retrieve operating manuals, recovery guidelines, and maintenance procedures for a machine.

    Parameters:
        machine_id: Target machine identifier (e.g., 'M-CUT-01', 'M-ASM-02').
        query: Optional supplementary query context (e.g., 'bearing failure', 'spindle error').
        top_k: Maximum number of passages to return.
        persist_dir: Location of the persistent ChromaDB directory.

    Returns:
        RetrievalResult with machine-specific procedural guidance.
    """
    retriever = get_default_retriever(persist_dir=persist_dir)
    return retriever.retrieve_by_machine(machine_id=machine_id, query=query, top_k=top_k)


def retrieve_disruption_guidance(
    disruption_type: str,
    query: Optional[str] = None,
    top_k: int = 5,
    persist_dir: str | Path = "data/chroma_db",
) -> RetrievalResult:
    """Retrieve standard operating procedures and escalation policies for a disruption.

    Parameters:
        disruption_type: Category of disruption ('machine_breakdown', 'material_shortage', 'quality_failure').
        query: Optional query context (e.g., 'shortage of housing raw material').
        top_k: Maximum number of passages to return.
        persist_dir: Location of the persistent ChromaDB directory.

    Returns:
        RetrievalResult with disruption resolution protocols.
    """
    retriever = get_default_retriever(persist_dir=persist_dir)
    return retriever.retrieve_by_disruption(disruption_type=disruption_type, query=query, top_k=top_k)


def get_rag_collection_status(persist_dir: str | Path = "data/chroma_db") -> RAGCollectionStatus:
    """Inspect the status and statistics of the persistent local ChromaDB collection."""
    store = ChromaStoreManager(persist_dir=persist_dir)
    return store.get_status()
