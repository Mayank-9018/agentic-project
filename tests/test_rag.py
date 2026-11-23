"""Unit and integration test suite for the ChromaDB RAG layer."""
import shutil
import tempfile
import unittest
from pathlib import Path

from src.rag.chunker import DocumentChunker
from src.rag.embeddings import LocalFeatureEmbeddingFunction
from src.rag.loader import DocumentLoader
from src.rag.models import DocumentChunk, DocumentMetadata
from src.rag.retriever import RAGRetriever
from src.rag.store import ChromaStoreManager
from src.rag.tools import (
    get_rag_collection_status,
    retrieve_disruption_guidance,
    retrieve_machine_procedures,
    retrieve_planning_documents,
)


class TestRAGLayer(unittest.TestCase):
    """Test suite covering document loading, chunking, storage, and retrieval."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.doc_dir = Path(self.temp_dir) / "docs"
        self.doc_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir = Path(self.temp_dir) / "chroma"
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_fn = LocalFeatureEmbeddingFunction(model_name="test-hash-384")
        self.store = ChromaStoreManager(
            persist_dir=self.chroma_dir,
            collection_name="test_factory_rag",
            embedding_function=self.embedding_fn,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_document_loader_markdown(self):
        """Test markdown loader with frontmatter and sections."""
        md_file = self.doc_dir / "SOP-TEST-001.md"
        md_file.write_text(
            """---
title: "Test Machine Recovery"
document_id: "SOP-TEST-001"
document_type: "sop"
is_synthetic: true
---
# Test Machine Recovery Procedure

## 1. Safety Lockdown
Always cut main breaker before servicing spindle motors.

## 2. Alternate Routing
Re-route affected work orders to M-CUT-02.
""",
            encoding="utf-8",
        )
        loader = DocumentLoader()
        loaded = loader.load_file(md_file)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.metadata.document_id, "SOP-TEST-001")
        self.assertEqual(loaded.metadata.document_title, "Test Machine Recovery")
        self.assertTrue(loaded.metadata.is_synthetic)
        self.assertEqual(loaded.metadata.file_format, "md")
        self.assertEqual(len(loaded.pages), 1)

    def test_document_loader_txt(self):
        """Test plain text loader."""
        txt_file = self.doc_dir / "note.txt"
        txt_file.write_text("General guidance for factory line workers.\nCheck inventory every morning.", encoding="utf-8")
        loader = DocumentLoader()
        loaded = loader.load_file(txt_file)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.metadata.file_format, "txt")
        self.assertIn("General guidance", loaded.pages[0][1])

    def test_document_chunker_section_preservation(self):
        """Test section-aware splitting preserves headers and line metadata."""
        md_file = self.doc_dir / "SOP-SECTION.md"
        md_file.write_text(
            """# Title

## Safety Procedures
Wear goggles and heat-resistant gloves when handling extrusion nozzles.

## Escalation Path
Notify the shift supervisor immediately if downtime exceeds 45 minutes.
""",
            encoding="utf-8",
        )
        loader = DocumentLoader()
        loaded = loader.load_file(md_file)
        chunker = DocumentChunker(target_chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_document(loaded)

        self.assertGreaterEqual(len(chunks), 2)
        sections = [c.section for c in chunks]
        self.assertTrue(any("Safety Procedures" in s for s in sections))
        self.assertTrue(any("Escalation Path" in s for s in sections))
        for c in chunks:
            self.assertIn("content_hash", c.metadata)
            self.assertEqual(c.metadata["document_id"], loaded.metadata.document_id)

    def test_duplicate_chunk_detection(self):
        """Test that identical chunks are detected and skipped by content hash."""
        chunk1 = DocumentChunk(
            chunk_id="chunk-01",
            document_id="DOC-01",
            chunk_index=0,
            text="Laser cutter calibration requires standard quartz gauge block.",
            content_hash="hash-12345",
            metadata={"document_id": "DOC-01", "document_title": "Calibration Manual", "content_hash": "hash-12345"},
        )
        added, skipped = self.store.add_chunks([chunk1])
        self.assertEqual(added, 1)
        self.assertEqual(skipped, 0)

        # Attempt to insert same chunk again
        added2, skipped2 = self.store.add_chunks([chunk1])
        self.assertEqual(added2, 0)
        self.assertEqual(skipped2, 1)

    def test_retriever_ranking_and_threshold(self):
        """Test semantic retrieval ranking, relevance cutoff, and empty results."""
        # Ingest test document
        md_file = self.doc_dir / "SOP-CNC.md"
        md_file.write_text(
            """# CNC Milling Recovery
## Spindle Overheat
When M-CUT-01 triggers thermal alarms, activate auxiliary coolant pumps immediately.
If spindle exceeds 85C, pause job and inspect heat sink fins.
""",
            encoding="utf-8",
        )
        self.store.ingest_directory(self.doc_dir)

        retriever = RAGRetriever(self.store, default_relevance_threshold=0.1)
        result = retriever.retrieve("spindle overheat auxiliary coolant M-CUT-01", top_k=2)

        self.assertGreater(result.filtered_count, 0)
        self.assertIn("spindle", result.passages[0].text.lower())
        self.assertGreaterEqual(result.passages[0].score, 0.1)

        # High threshold should filter out low matches
        strict_result = retriever.retrieve("completely unrelated quantum teleportation", relevance_threshold=0.99)
        self.assertEqual(strict_result.filtered_count, 0)

    def test_synthetic_directory_ingestion(self):
        """Test ingestion of the real project synthetic document directory."""
        project_synthetic_dir = Path("data/documents/synthetic")
        if project_synthetic_dir.exists():
            res = self.store.ingest_directory(project_synthetic_dir)
            self.assertGreater(res["ingested_files"], 0)
            status = self.store.get_status()
            self.assertFalse(status.is_empty)
            self.assertGreater(status.total_chunks, 0)
            self.assertGreater(status.total_documents, 0)

            # Test specialized retrieval tools against ingested data
            retriever = RAGRetriever(self.store, default_relevance_threshold=0.1)
            mach_res = retriever.retrieve_by_machine("M-CUT-01", "breakdown")
            self.assertGreater(len(mach_res.passages), 0)
            self.assertTrue(mach_res.passages[0].is_synthetic)

            disr_res = retriever.retrieve_by_disruption("material_shortage", "shortage protocol")
            self.assertGreater(len(disr_res.passages), 0)


if __name__ == "__main__":
    unittest.main()
