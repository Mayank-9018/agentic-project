"""RAG Retrieval module using persistent ChromaDB and local embeddings."""
from src.rag.chunker import DocumentChunker
from src.rag.embeddings import LocalFeatureEmbeddingFunction, get_local_embedding_function
from src.rag.loader import DocumentLoader, LoadedDocument
from src.rag.models import (
    DocumentChunk,
    DocumentMetadata,
    RAGCollectionStatus,
    RetrievalPassage,
    RetrievalResult,
)
from src.rag.retriever import RAGRetriever
from src.rag.store import ChromaStoreManager
from src.rag.tools import (
    get_rag_collection_status,
    retrieve_disruption_guidance,
    retrieve_machine_procedures,
    retrieve_planning_documents,
)

__all__ = [
    "DocumentMetadata",
    "DocumentChunk",
    "RetrievalPassage",
    "RetrievalResult",
    "RAGCollectionStatus",
    "LoadedDocument",
    "DocumentLoader",
    "DocumentChunker",
    "LocalFeatureEmbeddingFunction",
    "get_local_embedding_function",
    "ChromaStoreManager",
    "RAGRetriever",
    "retrieve_planning_documents",
    "retrieve_machine_procedures",
    "retrieve_disruption_guidance",
    "get_rag_collection_status",
]
