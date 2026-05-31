"""A minimal, from-scratch vector store: a NumPy matrix + brute-force cosine search.

For corpora up to a few hundred thousand chunks this is plenty fast -- retrieval
is a single matrix-vector product. Swap in FAISS or a vector database when you
genuinely outgrow it (see the README's "future work").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, embeddings: np.ndarray, chunks: list[dict]):
        # embeddings: (N, D) float32, L2-normalized. chunks: list of dicts (text + metadata).
        self.embeddings = embeddings
        self.chunks = chunks

    def search(self, query_vec: np.ndarray, k: int) -> list[dict]:
        # cosine == dot product because every vector is already normalized
        scores = self.embeddings @ query_vec               # shape (N,)
        k = min(k, len(scores))
        # argpartition grabs the top-k cheaply; then we sort just those k.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        results = []
        for i in top_idx:
            hit = dict(self.chunks[int(i)])
            hit["score"] = float(scores[int(i)])
            results.append(hit)
        return results

    # --- persistence ---------------------------------------------------
    def save(self, index_dir: Path, meta: dict) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self.embeddings)
        (index_dir / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8"
        )
        (index_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: Path) -> tuple["VectorStore", dict]:
        if not (index_dir / "embeddings.npy").exists():
            raise SystemExit(f"No index found in {index_dir}. Build it first: python ingest.py")
        embeddings = np.load(index_dir / "embeddings.npy")
        chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        return cls(embeddings, chunks), meta
