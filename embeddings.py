"""Thin wrappers around sentence-transformers for embedding and reranking.

Both models run locally on your machine and download once from Hugging Face on
first use (a few hundred MB). After that they are cached and work offline.
"""
from __future__ import annotations

import numpy as np


class Embedder:
    """Bi-encoder: turns text into normalized vectors for fast similarity search."""

    def __init__(self, model_name: str, query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer  # lazy import (heavy)
        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix

    def embed_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,   # so a dot product equals cosine similarity
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode(
            self.query_prefix + text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype("float32")


class Reranker:
    """Cross-encoder: re-scores (query, passage) pairs jointly for higher precision."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # lazy import
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        pairs = [(query, p) for p in passages]
        scores = self.model.predict(pairs)
        return [float(s) for s in scores]
