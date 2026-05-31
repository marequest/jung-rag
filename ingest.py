"""Build the vector index from documents in data/raw (falls back to the sample).

Usage:
    python ingest.py

This step is FREE: embeddings are computed locally. Only asking questions
(cli.py) and full evaluation (evaluate.py --full) call the paid LLM API.
"""
from __future__ import annotations

import sys

import config
from chunking import load_chunks
from embeddings import Embedder
from store import VectorStore


def main() -> None:
    # Prefer your real corpus; fall back to the tiny synthetic sample.
    real = list(config.RAW_DIR.glob("**/*.pdf")) + list(config.RAW_DIR.glob("**/*.txt"))
    if real:
        dirs = [config.RAW_DIR]
    else:
        print(f"No documents in {config.RAW_DIR} -- using the synthetic sample instead.")
        print("Drop your Jung PDFs into data/raw/ and re-run for a real index.\n")
        dirs = [config.SAMPLE_DIR]

    print("1/3  Reading & chunking documents...")
    chunks = load_chunks(dirs, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not chunks:
        sys.exit("No text extracted. If your PDFs are scanned images, see the README (OCR).")
    print(f"     {len(chunks)} chunks from {len({c.source for c in chunks})} file(s).")

    print(f"2/3  Embedding with {config.EMBEDDING_MODEL} (first run downloads the model)...")
    embedder = Embedder(config.EMBEDDING_MODEL, config.QUERY_PREFIX)
    vectors = embedder.embed_passages([c.text for c in chunks])

    print("3/3  Saving index...")
    payload = [
        {"text": c.text, "source": c.source, "page": c.page, "chunk_id": c.chunk_id}
        for c in chunks
    ]
    store = VectorStore(vectors, payload)
    store.save(config.INDEX_DIR, meta={
        "embedding_model": config.EMBEDDING_MODEL,
        "dim": int(vectors.shape[1]),
        "count": int(vectors.shape[0]),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
    })
    print(f"\nDone. Indexed {vectors.shape[0]} chunks ({vectors.shape[1]}-dim) -> {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
