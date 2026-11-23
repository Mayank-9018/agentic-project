"""Section-aware and recursive text chunker preserving heading and page metadata."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional
from src.rag.loader import LoadedDocument
from src.rag.models import DocumentChunk


class DocumentChunker:
    """Chunks documents into coherent passages preserving heading and page context."""

    def __init__(self, target_chunk_size: int = 600, chunk_overlap: int = 100):
        self.target_chunk_size = target_chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: LoadedDocument) -> List[DocumentChunk]:
        """Split a loaded document into chunks tagged with provenance metadata."""
        chunks: List[DocumentChunk] = []
        chunk_idx = 0
        meta = document.metadata

        for page_num, page_text in document.pages:
            sections = self._split_by_sections(page_text)
            for section_title, section_text in sections:
                sub_chunks = self._sliding_window_split(section_text)
                for text_passage in sub_chunks:
                    text_passage = text_passage.strip()
                    if not text_passage or len(text_passage) < 20:
                        continue

                    chunk_hash = hashlib.sha256(text_passage.encode("utf-8")).hexdigest()
                    chunk_id = f"{meta.document_id}-c{chunk_idx:03d}"

                    # Flat metadata suitable for ChromaDB storage (scalars only)
                    chunk_meta: Dict[str, Any] = {
                        "chunk_id": chunk_id,
                        "document_id": meta.document_id,
                        "document_title": meta.document_title,
                        "original_filename": meta.original_filename,
                        "source_path": meta.source_path,
                        "document_type": meta.document_type,
                        "file_format": meta.file_format,
                        "is_synthetic": meta.is_synthetic,
                        "page_number": page_num,
                        "section": section_title or "General",
                        "content_hash": chunk_hash,
                        "ingested_at": meta.ingested_at,
                    }

                    chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            document_id=meta.document_id,
                            chunk_index=chunk_idx,
                            text=text_passage,
                            content_hash=chunk_hash,
                            section=section_title or "General",
                            page_number=page_num,
                            metadata=chunk_meta,
                        )
                    )
                    chunk_idx += 1

        return chunks

    def _split_by_sections(self, text: str) -> List[tuple[str, str]]:
        """Split text by markdown headers or numbered sections."""
        pattern = r"(?m)^(#{1,4}\s+[^\n]+|[0-9]+\.\s+[^\n]+)"
        splits = re.split(pattern, text)

        if len(splits) <= 1:
            return [("General", text)]

        sections: List[tuple[str, str]] = []
        # First chunk before any header
        first_chunk = splits[0].strip()
        if first_chunk:
            sections.append(("Introduction", first_chunk))

        for i in range(1, len(splits), 2):
            header = splits[i].strip().lstrip("#").strip()
            content = splits[i + 1].strip() if (i + 1) < len(splits) else ""
            if content:
                sections.append((header, content))

        return sections

    def _sliding_window_split(self, text: str) -> List[str]:
        """Split long section text into overlapping passages by paragraphs/sentences."""
        paragraphs = text.split("\n\n")
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_len = len(para)
            if current_len + para_len > self.target_chunk_size and current:
                joined = "\n\n".join(current)
                chunks.append(joined)
                # Keep last paragraph for overlap if within overlap budget
                if len(current[-1]) <= self.chunk_overlap:
                    current = [current[-1], para]
                    current_len = len(current[0]) + para_len
                else:
                    current = [para]
                    current_len = para_len
            else:
                current.append(para)
                current_len += para_len + 2

        if current:
            chunks.append("\n\n".join(current))

        return chunks
