"""Document loader supporting Markdown, Plain Text, PDF, and DOCX formats."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from src.rag.models import DocumentMetadata


class LoadedDocument:
    """Represents raw extracted text pages/sections and associated metadata."""

    def __init__(
        self,
        metadata: DocumentMetadata,
        content: str,
        pages: Optional[List[Tuple[int, str]]] = None,
    ):
        self.metadata = metadata
        self.content = content
        self.pages = pages or [(1, content)]


class DocumentLoader:
    """Loads and extracts text from Markdown, TXT, PDF, and DOCX files."""

    SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx"}

    @classmethod
    def is_supported(cls, file_path: Path) -> bool:
        return file_path.suffix.lower() in cls.SUPPORTED_EXTENSIONS

    @classmethod
    def load_file(cls, file_path: Path, is_synthetic: Optional[bool] = None) -> LoadedDocument:
        """Load and extract text from a single document file."""
        file_path = Path(file_path).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"Document file not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format '{ext}'. Supported: {sorted(cls.SUPPORTED_EXTENSIONS)}")

        # Auto-detect synthetic flag from path or filename if not explicitly provided
        if is_synthetic is None:
            is_synth = "synthetic" in str(file_path).lower() or "synthetic" in file_path.name.lower()
        else:
            is_synth = is_synthetic

        raw_bytes = file_path.read_bytes()
        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        if ext == ".md":
            doc = cls._load_markdown(file_path, raw_bytes, content_hash, is_synth)
        elif ext == ".txt":
            doc = cls._load_text(file_path, raw_bytes, content_hash, is_synth)
        elif ext == ".pdf":
            doc = cls._load_pdf(file_path, raw_bytes, content_hash, is_synth)
        elif ext == ".docx":
            doc = cls._load_docx(file_path, raw_bytes, content_hash, is_synth)
        else:
            raise ValueError(f"Unhandled file extension {ext}")

        return doc

    @classmethod
    def load_directory(
        cls, directory_path: Path, recursive: bool = True
    ) -> List[LoadedDocument]:
        """Scan and load all supported documents from a directory."""
        dir_path = Path(directory_path).resolve()
        if not dir_path.exists() or not dir_path.is_dir():
            raise FileNotFoundError(f"Document directory does not exist: {dir_path}")

        pattern = "**/*" if recursive else "*"
        documents: List[LoadedDocument] = []

        for p in dir_path.glob(pattern):
            if p.is_file() and cls.is_supported(p):
                try:
                    doc = cls.load_file(p)
                    documents.append(doc)
                except Exception as exc:
                    # Log or skip unreadable file
                    continue

        return documents

    @classmethod
    def _extract_title(cls, text: str, fallback: str) -> str:
        """Extract title from first markdown/text heading or fallback to filename."""
        lines = text.strip().splitlines()
        for line in lines[:5]:
            line = line.strip()
            if line.startswith("# "):
                return line.lstrip("# ").strip()
            elif line.startswith("Title:") or line.startswith("TITLE:"):
                return line.split(":", 1)[1].strip()
        return fallback

    @classmethod
    def _detect_doc_type(cls, filename: str, content: str) -> str:
        name_lower = filename.lower()
        content_lower = content[:500].lower()
        if "sop" in name_lower or "procedure" in content_lower:
            return "sop"
        if "pol" in name_lower or "policy" in content_lower:
            return "policy"
        if "manual" in name_lower or "manual" in content_lower:
            return "manual"
        if "guideline" in name_lower or "guideline" in content_lower:
            return "guideline"
        return "document"

    @classmethod
    def _clean_text(cls, text: str) -> str:
        """Normalize line breaks and remove redundant control characters."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @classmethod
    def _parse_frontmatter(cls, text: str) -> tuple[Dict[str, Any], str]:
        """Extract YAML-like frontmatter if present."""
        meta: Dict[str, Any] = {}
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 3:
                yaml_block = parts[1]
                body = parts[2]
                for line in yaml_block.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        clean_v = v.strip().strip('"').strip("'")
                        if clean_v.lower() == "true":
                            clean_v = True
                        elif clean_v.lower() == "false":
                            clean_v = False
                        meta[k.strip()] = clean_v
                return meta, body
        return meta, text

    @classmethod
    def _load_markdown(
        cls, file_path: Path, raw_bytes: bytes, content_hash: str, is_synth: bool
    ) -> LoadedDocument:
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        frontmatter, cleaned_body = cls._parse_frontmatter(raw_text)
        cleaned = cls._clean_text(cleaned_body)

        fallback_title = file_path.stem.replace("_", " ")
        title = frontmatter.get("title") or cls._extract_title(cleaned, fallback_title)
        doc_id = frontmatter.get("document_id") or f"doc-{content_hash[:12]}"
        doc_type = frontmatter.get("document_type") or cls._detect_doc_type(file_path.name, cleaned)
        if "is_synthetic" in frontmatter:
            is_synth = bool(frontmatter["is_synthetic"])

        meta = DocumentMetadata(
            document_id=doc_id,
            document_title=title,
            original_filename=file_path.name,
            source_path=str(file_path),
            document_type=doc_type,
            file_format="md",
            is_synthetic=is_synth,
            content_hash=content_hash,
            page_count=1,
        )
        return LoadedDocument(metadata=meta, content=cleaned, pages=[(1, cleaned)])

    @classmethod
    def _load_text(
        cls, file_path: Path, raw_bytes: bytes, content_hash: str, is_synth: bool
    ) -> LoadedDocument:
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        cleaned = cls._clean_text(raw_text)
        title = cls._extract_title(cleaned, file_path.stem.replace("_", " "))
        doc_type = cls._detect_doc_type(file_path.name, cleaned)

        meta = DocumentMetadata(
            document_id=f"doc-{content_hash[:12]}",
            document_title=title,
            original_filename=file_path.name,
            source_path=str(file_path),
            document_type=doc_type,
            file_format="txt",
            is_synthetic=is_synth,
            content_hash=content_hash,
            page_count=1,
        )
        return LoadedDocument(metadata=meta, content=cleaned, pages=[(1, cleaned)])

    @classmethod
    def _load_pdf(
        cls, file_path: Path, raw_bytes: bytes, content_hash: str, is_synth: bool
    ) -> LoadedDocument:
        pages: List[Tuple[int, str]] = []
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            for page_num in range(len(doc)):
                page_text = doc[page_num].get_text("text")
                cleaned_page = cls._clean_text(page_text)
                if cleaned_page:
                    pages.append((page_num + 1, cleaned_page))
        except Exception:
            # Fallback to pypdfium2 if fitz fails
            try:
                import pypdfium2 as pdfium
                pdf = pdfium.PdfDocument(raw_bytes)
                for page_num in range(len(pdf)):
                    textpage = pdf[page_num].get_textpage()
                    page_text = textpage.get_text_range()
                    cleaned_page = cls._clean_text(page_text)
                    if cleaned_page:
                        pages.append((page_num + 1, cleaned_page))
            except Exception as e:
                raise RuntimeError(f"Failed to extract PDF text from {file_path}: {e}") from e

        if not pages:
            pages = [(1, "")]

        full_content = "\n\n".join(text for _, text in pages)
        title = cls._extract_title(full_content, file_path.stem.replace("_", " "))
        doc_type = cls._detect_doc_type(file_path.name, full_content)

        meta = DocumentMetadata(
            document_id=f"doc-{content_hash[:12]}",
            document_title=title,
            original_filename=file_path.name,
            source_path=str(file_path),
            document_type=doc_type,
            file_format="pdf",
            is_synthetic=is_synth,
            content_hash=content_hash,
            page_count=len(pages),
        )
        return LoadedDocument(metadata=meta, content=full_content, pages=pages)

    @classmethod
    def _load_docx(
        cls, file_path: Path, raw_bytes: bytes, content_hash: str, is_synth: bool
    ) -> LoadedDocument:
        try:
            import io
            import docx
            doc = docx.Document(io.BytesIO(raw_bytes))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            full_content = cls._clean_text("\n\n".join(paragraphs))
        except Exception as e:
            raise RuntimeError(f"Failed to extract DOCX text from {file_path}: {e}") from e

        title = cls._extract_title(full_content, file_path.stem.replace("_", " "))
        doc_type = cls._detect_doc_type(file_path.name, full_content)

        meta = DocumentMetadata(
            document_id=f"doc-{content_hash[:12]}",
            document_title=title,
            original_filename=file_path.name,
            source_path=str(file_path),
            document_type=doc_type,
            file_format="docx",
            is_synthetic=is_synth,
            content_hash=content_hash,
            page_count=1,
        )
        return LoadedDocument(metadata=meta, content=full_content, pages=[(1, full_content)])

