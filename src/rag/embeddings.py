"""Local embedding function management for ChromaDB vector operations."""
from __future__ import annotations

import hashlib
import logging
from typing import Any, List, Optional
import numpy as np

logger = logging.getLogger(__name__)


class LocalFeatureEmbeddingFunction:
    """Lightweight local CPU embedding function ensuring 100% offline functionality.

    Generates stable normalized 384-dimensional dense vectors using hashed term
    features and character n-grams. Compatible with ChromaDB EmbeddingFunction protocol.
    Used as an immediate offline-capable fallback or test vectorizer.
    """

    DIMENSION = 384

    def __init__(self, model_name: str = "local-deterministic-384"):
        self.model_name = model_name

    def __call__(self, input: List[str]) -> List[List[float]]:
        return self.embed_documents(input)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for text in texts:
            vec = np.zeros(self.DIMENSION, dtype=np.float32)
            words = text.lower().split()
            for w in words:
                # Hash word into bucket
                h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
                idx = h % self.DIMENSION
                sign = 1.0 if (h // self.DIMENSION) % 2 == 0 else -1.0
                vec[idx] += sign

            # Character 3-grams
            for i in range(len(text) - 2):
                tri = text[i : i + 3].lower()
                h = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16)
                idx = h % self.DIMENSION
                vec[idx] += 0.5

            norm = np.linalg.norm(vec)
            if norm > 1e-6:
                vec = vec / norm
            embeddings.append(vec.tolist())
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def get_local_embedding_function(
    model_name: Optional[str] = None,
    use_onnx: bool = True,
) -> Any:
    """Return a local embedding function compatible with ChromaDB.

    Parameters:
        model_name: Optional model identifier (default: 'all-MiniLM-L6-v2').
        use_onnx: Whether to attempt loading ChromaDB's ONNX all-MiniLM-L6-v2 engine.

    Returns:
        ChromaDB-compatible EmbeddingFunction instance.
    """
    model = model_name or "all-MiniLM-L6-v2"

    if use_onnx:
        try:
            import chromadb.utils.embedding_functions as ef
            # DefaultEmbeddingFunction downloads ONNX all-MiniLM-L6-v2 (~80MB) and runs locally on CPU
            return ef.DefaultEmbeddingFunction()
        except Exception as exc:
            logger.info("ChromaDB ONNX embedding not active (%s); falling back to LocalFeatureEmbeddingFunction.", exc)

    return LocalFeatureEmbeddingFunction(model_name=model)

