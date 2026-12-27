"""Local CPU embedding module using Sentence Transformers (all-MiniLM-L6-v2).

Features:
- Singleton model caching so we never load duplicate copies into RAM.
- L2-normalized float32 embeddings so FAISS inner product equals cosine similarity.
- Optional disk caching keyed by document hash + chunking configuration.
"""

from __future__ import annotations

from pathlib import Path
import threading
import numpy as np

import config

_MODEL_LOCK = threading.Lock()
_EMBEDDING_MODELS: dict[str, object] = {}


def get_embedding_model(model_name: str = config.EMBEDDING_MODEL_NAME):
    """Load and cache the SentenceTransformer model on CPU."""
    with _MODEL_LOCK:
        if model_name not in _EMBEDDING_MODELS:
            # Import lazily so lightweight tests/UI startup remain fast
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device="cpu")
            _EMBEDDING_MODELS[model_name] = model
        return _EMBEDDING_MODELS[model_name]


def embed_texts(
    texts: list[str],
    model_name: str = config.EMBEDDING_MODEL_NAME,
    batch_size: int = config.EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """Compute L2-normalized float32 embeddings for a list of strings."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = get_embedding_model(model_name)
    with _MODEL_LOCK:
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(
    query: str,
    model_name: str = config.EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """Compute a normalized (1, D) float32 embedding for a single query string."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query text cannot be empty.")
    return embed_texts([cleaned], model_name=model_name, batch_size=1)


def cache_embeddings(cache_path: Path, embeddings: np.ndarray) -> None:
    """Persist embeddings matrix to disk as a .npy file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)


def load_cached_embeddings(cache_path: Path) -> np.ndarray | None:
    """Load cached embeddings if present and readable."""
    if cache_path.exists():
        try:
            return np.load(cache_path)
        except Exception:
            return None
    return None
