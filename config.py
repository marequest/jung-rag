"""Central configuration for the Jungian RAG system.

Everything tunable lives here so experiments are one edit away.
Any value can be overridden with an environment variable (or a line in .env).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)  # pull ANTHROPIC_API_KEY and any overrides from a local .env file
# override=True so values in .env win even if the same var is already exported
# (empty/stale shell vars otherwise silently shadow your real key)

# --- Paths -------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"        # put YOUR own PDFs / .txt here (gitignored)
SAMPLE_DIR = ROOT / "data" / "sample"  # tiny synthetic corpus so the repo runs out of the box
INDEX_DIR = ROOT / "index"             # the built vector index lands here (gitignored)

# --- Embedding model (runs locally, no API key, free) ------------------
# bge-base-en-v1.5 is a strong, widely used English retrieval model (768-dim).
# For a much faster / lighter run on a big corpus or a CPU-only laptop, switch to
# "sentence-transformers/all-MiniLM-L6-v2" (384-dim) and set QUERY_PREFIX="".
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

# bge retrieval models expect a short instruction prepended to the QUERY only
# (not to the documents). Leave empty for models that don't need it.
QUERY_PREFIX = os.getenv(
    "QUERY_PREFIX",
    "Represent this sentence for searching relevant passages: ",
)

# --- Reranking (optional, but a big precision win) ---------------------
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
# A cross-encoder scores (query, passage) pairs jointly. It is slower than the
# bi-encoder, so we only run it on the top RETRIEVE_K candidates.
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# --- Chunking ----------------------------------------------------------
# Sizes are in CHARACTERS (~4 chars ~= 1 token). 1200/200 ~= 300/50 tokens.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# --- Retrieval ---------------------------------------------------------
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "20"))   # candidates pulled by the bi-encoder
TOP_K = int(os.getenv("TOP_K", "5"))              # passages kept after rerank -> sent to the LLM
# If the best cosine similarity is below this, abstain instead of guessing.
# Cosine is in [-1, 1]; ~0.3 is a sane floor for bge. Tune it on your own data.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))

# --- Generation (Anthropic) -------------------------------------------
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001")  # cheap + fast
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))

# Rough price per 1M tokens (USD). VERIFY current pricing and update these.
# The token COUNTS the app reports are exact; the dollar figure is just an
# estimate derived from these rates.
PRICE_PER_MTOK = {
    "input": float(os.getenv("PRICE_IN", "1.00")),
    "output": float(os.getenv("PRICE_OUT", "5.00")),
}
