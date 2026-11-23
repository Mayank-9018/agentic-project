"""Data models for Document Ingestion, Chunking, and Retrieval in the RAG layer."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata detailing source provenance and classification of a document."""
    document_id: str
    document_title: str
    original_filename: str
    source_path: str
    document_type: str  # e.g., "sop", "policy", "manual", "guide"
    file_format: str  # "pdf", "docx", "txt", "md"
    is_synthetic: bool = False
    content_hash: str
    page_count: int = 1
    ingested_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DocumentChunk(BaseModel):
    """An individual text passage extracted and chunked from a document."""
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    content_hash: str
    section: Optional[str] = None
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalPassage(BaseModel):
    """A retrieved passage enriched with relevance metrics and provenance."""
    passage_id: str
    text: str
    document_title: str
    document_id: str
    source_path: str
    section: Optional[str] = None
    page_number: Optional[int] = None
    is_synthetic: bool
    score: float  # Normalized similarity score (0.0 to 1.0, higher is better)
    distance: float  # Raw distance metric from vector database
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Result payload returned by semantic retrieval operations."""
    query: str
    passages: List[RetrievalPassage]
    total_found: int
    filtered_count: int
    relevance_threshold: float
    message: str


class RAGCollectionStatus(BaseModel):
    """Summary of the persistent local ChromaDB collection status."""
    collection_name: str
    persist_directory: str
    total_chunks: int
    total_documents: int
    document_titles: List[str]
    embedding_model_name: str
    is_empty: bool
