"""Persistent ChromaDB vector store manager for factory documents."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from src.rag.chunker import DocumentChunker
from src.rag.embeddings import get_local_embedding_function
from src.rag.loader import DocumentLoader, LoadedDocument
from src.rag.models import DocumentChunk, RAGCollectionStatus

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NAME = "factory_knowledge_base"


class ChromaStoreManager:
    """Manages persistent ChromaDB vector storage for factory procedural documents.

    Guarantees:
    - 100% local persistence in a dedicated directory.
    - Zero external cloud/API calls for embeddings.
    - Duplicate detection and prevention based on content SHA-256 hashes.
    - Flat scalar metadata compatible with ChromaDB constraints.
    - Full inspection of collection statistics and document manifests.
    """

    def __init__(
        self,
        persist_dir: str | Path = "data/chroma_db",
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_function: Any = None,
        distance_metric: str = "cosine",
    ):
        self.persist_dir = Path(persist_dir).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.distance_metric = distance_metric

        if embedding_function is None:
            self.embedding_function = get_local_embedding_function()
        else:
            self.embedding_function = embedding_function

        # Initialize persistent Chroma client
        self._client: ClientAPI = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection: Collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Collection:
        """Retrieve or initialize the Chroma collection with the configured metric."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": self.distance_metric},
        )

    @property
    def collection(self) -> Collection:
        """Return the underlying ChromaDB collection."""
        return self._collection

    def ingest_directory(
        self,
        directory: str | Path,
        recursive: bool = True,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
    ) -> Dict[str, Any]:
        """Ingest all supported documents from a directory into ChromaDB.

        Returns:
            Dictionary with counts: ingested_files, total_chunks_added, skipped_chunks.
        """
        loader = DocumentLoader()
        chunker = DocumentChunker(target_chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        loaded_docs = loader.load_directory(directory, recursive=recursive)

        if not loaded_docs:
            return {
                "ingested_files": 0,
                "total_chunks_added": 0,
                "skipped_chunks": 0,
                "message": f"No supported documents found in {directory}.",
            }

        total_added = 0
        total_skipped = 0
        ingested_files = 0

        for doc in loaded_docs:
            chunks = chunker.chunk_document(doc)
            added, skipped = self.add_chunks(chunks)
            total_added += added
            total_skipped += skipped
            if added > 0:
                ingested_files += 1

        return {
            "ingested_files": ingested_files,
            "total_chunks_added": total_added,
            "skipped_chunks": total_skipped,
            "message": f"Ingested {ingested_files} files, {total_added} chunks added ({total_skipped} duplicates skipped).",
        }

    def add_chunks(self, chunks: List[DocumentChunk]) -> tuple[int, int]:
        """Add chunks to ChromaDB avoiding duplicate content hashes.

        Returns:
            tuple (added_count, skipped_count)
        """
        if not chunks:
            return 0, 0

        # Retrieve existing IDs and content hashes to prevent duplicates
        existing = self._collection.get(include=["metadatas"])
        existing_hashes: Set[str] = set()
        existing_ids: Set[str] = set(existing.get("ids", []))

        if existing and existing.get("metadatas"):
            for m in existing["metadatas"]:
                if m and "content_hash" in m:
                    existing_hashes.add(m["content_hash"])

        ids_to_add: List[str] = []
        documents_to_add: List[str] = []
        metadatas_to_add: List[Dict[str, Any]] = []

        skipped_count = 0
        for chunk in chunks:
            # Check duplicate by chunk_id or content_hash
            if chunk.chunk_id in existing_ids or chunk.content_hash in existing_hashes:
                skipped_count += 1
                continue

            ids_to_add.append(chunk.chunk_id)
            documents_to_add.append(chunk.text)
            # Ensure all metadata values are primitive scalars
            clean_meta: Dict[str, Any] = {}
            for k, v in chunk.metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_meta[k] = v
                elif v is None:
                    clean_meta[k] = ""
                else:
                    clean_meta[k] = str(v)
            metadatas_to_add.append(clean_meta)

            existing_hashes.add(chunk.content_hash)
            existing_ids.add(chunk.chunk_id)

        if ids_to_add:
            self._collection.add(
                ids=ids_to_add,
                documents=documents_to_add,
                metadatas=metadatas_to_add,
            )

        return len(ids_to_add), skipped_count

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks associated with a specific document_id."""
        existing = self._collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        ids = existing.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
            return len(ids)
        return 0

    def reset_collection(self) -> None:
        """Delete and recreate the collection, wiping all indexed vectors."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._get_or_create_collection()
        # Reset global singleton retriever so it doesn't hold stale collection handle
        from src.rag import tools
        tools._DEFAULT_STORE = self
        tools._DEFAULT_RETRIEVER = None

    def get_status(self) -> RAGCollectionStatus:
        """Inspect collection health, counts, and manifest."""
        count = self._collection.count()
        doc_titles: Set[str] = set()

        if count > 0:
            records = self._collection.get(include=["metadatas"])
            if records and records.get("metadatas"):
                for m in records["metadatas"]:
                    if m and "document_title" in m:
                        doc_titles.add(m["document_title"])

        model_name = getattr(self.embedding_function, "model_name", "all-MiniLM-L6-v2")

        return RAGCollectionStatus(
            collection_name=self.collection_name,
            persist_directory=str(self.persist_dir),
            total_chunks=count,
            total_documents=len(doc_titles),
            document_titles=sorted(list(doc_titles)),
            embedding_model_name=model_name,
            is_empty=(count == 0),
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Perform raw semantic search against the collection."""
        if self._collection.count() == 0:
            return {"ids": [[]], "distances": [[]], "documents": [[]], "metadatas": [[]]}

        kwargs: Dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, self._collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            kwargs["where"] = where_filter

        return self._collection.query(**kwargs)
