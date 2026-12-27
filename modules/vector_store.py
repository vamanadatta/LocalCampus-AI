"""FAISS CPU vector store for fast local passage retrieval.

Uses `IndexFlatIP` on L2-normalized embeddings, which computes exact cosine
similarity without approximation or GPU dependencies. Supports saving/loading
indexes and metadata to disk for caching and quick re-opening.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import faiss

# Avoid OpenMP thread-pool conflicts when torch and faiss-cpu share a process
try:
    faiss.omp_set_num_threads(1)
except Exception:
    pass

from modules.text_chunker import TextChunk


@dataclass
class RetrievalResult:
    """A retrieved document chunk paired with its cosine similarity score."""

    chunk: TextChunk
    score: float
    rank: int


class FAISSVectorStore:
    """In-memory and disk-persistable FAISS CPU index paired with TextChunk metadata."""

    def __init__(self, dimension: int | None = None) -> None:
        self.dimension = dimension
        self.index: faiss.IndexFlatIP | None = (
            faiss.IndexFlatIP(dimension) if dimension is not None else None
        )
        self.chunks: list[TextChunk] = []

    @property
    def count(self) -> int:
        return len(self.chunks)

    def build(self, chunks: list[TextChunk], embeddings: np.ndarray) -> None:
        """Build a fresh FAISS index from chunks and L2-normalized embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and embeddings ({len(embeddings)})."
            )
        if not chunks:
            self.chunks = []
            self.index = None
            self.dimension = None
            return

        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vecs.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {vecs.shape}.")

        # Ensure vectors are L2-normalized so inner product == cosine similarity
        faiss.normalize_L2(vecs)

        self.dimension = int(vecs.shape[1])
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vecs)
        self.chunks = list(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[RetrievalResult]:
        """Return the top_k most similar passages sorted by cosine similarity."""
        if self.index is None or not self.chunks or top_k <= 0:
            return []

        q = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        faiss.normalize_L2(q)

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q, k)

        results: list[RetrievalResult] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(
                RetrievalResult(
                    chunk=self.chunks[int(idx)],
                    score=float(score),
                    rank=rank,
                )
            )
        return results

    def save(self, directory: Path) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        if self.index is None:
            raise ValueError("Cannot save an empty vector store.")
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        meta = [chunk.to_dict() for chunk in self.chunks]
        (directory / "chunks.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "FAISSVectorStore | None":
        """Load a previously saved FAISS index and metadata, or return None."""
        index_path = directory / "index.faiss"
        meta_path = directory / "chunks.json"
        if not index_path.exists() or not meta_path.exists():
            return None
        try:
            index = faiss.read_index(str(index_path))
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            chunks = [TextChunk.from_dict(item) for item in raw_meta]
            if index.ntotal != len(chunks):
                return None
            store = cls()
            store.index = index
            store.dimension = index.d
            store.chunks = chunks
            return store
        except Exception:
            return None
