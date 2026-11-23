"""High-level semantic retriever and evidence extractor for factory procedural knowledge."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.rag.models import RetrievalPassage, RetrievalResult
from src.rag.store import ChromaStoreManager

logger = logging.getLogger(__name__)


class RAGRetriever:
    """Semantic retrieval engine with relevance thresholding, filtering, and scoring.

    Converts distance metrics into normalized similarity scores (0.0 - 1.0),
    filters out sub-threshold noise, and provides transparent provenance.
    """

    def __init__(
        self,
        store_manager: ChromaStoreManager,
        default_relevance_threshold: float = 0.25,
    ):
        self.store = store_manager
        self.default_relevance_threshold = default_relevance_threshold

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        relevance_threshold: Optional[float] = None,
    ) -> RetrievalResult:
        """Search the ChromaDB knowledge base and return ranked, filtered passages.

        Parameters:
            query: User or agent semantic search query.
            top_k: Maximum number of passages to return.
            filters: ChromaDB metadata filter (e.g. {"document_type": "sop"}).
            relevance_threshold: Minimum similarity score (0.0 to 1.0).

        Returns:
            RetrievalResult containing ranked passages and provenance.
        """
        threshold = relevance_threshold if relevance_threshold is not None else self.default_relevance_threshold

        status = self.store.get_status()
        if status.is_empty:
            return RetrievalResult(
                query=query,
                passages=[],
                total_found=0,
                filtered_count=0,
                relevance_threshold=threshold,
                message="ChromaDB knowledge base is currently empty. No factory procedural documents are indexed.",
            )

        results = self.store.query(query_text=query, n_results=top_k, where_filter=filters)

        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        total_found = len(ids)
        passages: List[RetrievalPassage] = []

        for i in range(total_found):
            dist = float(distances[i]) if distances else 0.0
            # For cosine distance, similarity = 1 - distance (or max(0, 1 - dist/2) depending on space)
            # ChromaDB cosine distance is in [0, 2]. Similarity = 1.0 - (dist / 2.0)
            similarity = max(0.0, min(1.0, 1.0 - (dist / 2.0)))

            if similarity < threshold:
                continue

            meta = metadatas[i] if metadatas else {}
            passage = RetrievalPassage(
                passage_id=ids[i],
                text=documents[i] if documents else "",
                document_title=str(meta.get("document_title", "Untitled Document")),
                document_id=str(meta.get("document_id", "DOC-UNKNOWN")),
                source_path=str(meta.get("source_path", "")),
                section=meta.get("section"),
                page_number=meta.get("page_number") if isinstance(meta.get("page_number"), int) else None,
                is_synthetic=bool(meta.get("is_synthetic", False)),
                score=round(similarity, 4),
                distance=round(dist, 4),
                metadata=meta,
            )
            passages.append(passage)

        # Sort by similarity score descending
        passages.sort(key=lambda p: p.score, reverse=True)

        if not passages:
            message = (
                f"No passages met the relevance threshold ({threshold:.2f}) for query: '{query}'. "
                f"Found {total_found} candidates below threshold."
            )
        else:
            message = f"Found {len(passages)} relevant passages for query: '{query}'."

        return RetrievalResult(
            query=query,
            passages=passages,
            total_found=total_found,
            filtered_count=len(passages),
            relevance_threshold=threshold,
            message=message,
        )

    def retrieve_by_machine(
        self,
        machine_id: str,
        query: Optional[str] = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Retrieve SOPs, manuals, and maintenance guidelines relevant to a machine."""
        effective_query = f"{machine_id} machine maintenance procedure operation recovery"
        if query:
            effective_query = f"{machine_id} {query}"

        # Retrieve across the knowledge base with the machine-specific query
        return self.retrieve(query=effective_query, top_k=top_k)

    def retrieve_by_disruption(
        self,
        disruption_type: str,
        query: Optional[str] = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Retrieve SOPs and recovery protocols for a disruption category."""
        effective_query = f"disruption recovery protocol {disruption_type} mitigation policy"
        if query:
            effective_query = f"{disruption_type} {query}"

        return self.retrieve(query=effective_query, top_k=top_k)
