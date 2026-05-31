"""Load source documents and split them into overlapping, retrieval-sized chunks.

Supports .pdf (via pypdf) and .txt. PDFs are read page by page so every chunk
keeps a page number for citation. Scanned / image-only PDFs won't yield text
with pypdf -- see the README for the OCR fallback.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str          # file name
    page: int | None     # 1-based page number for PDFs, None for .txt
    chunk_id: int         # running index across the whole corpus


def _clean(text: str) -> str:
    """Collapse whitespace and strip null bytes left over from PDF extraction."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sentences(text: str) -> list[str]:
    """Naive but robust sentence splitter (terminal punctuation + whitespace)."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Pack sentences into ~chunk_size-char windows with sentence-level overlap.

    Cutting on sentence boundaries (instead of a fixed character count) avoids
    slicing an argument in half -- which matters a lot for dense source text.
    """
    text = _clean(text)
    if not text:
        return []

    sentences = _split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    length = 0

    for sent in sentences:
        if length + len(sent) + 1 > chunk_size and current:
            chunks.append(" ".join(current))
            # Carry trailing sentences (up to `overlap` chars) into the next chunk.
            tail: list[str] = []
            tail_len = 0
            for s in reversed(current):
                if tail_len + len(s) + 1 > overlap:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            current = tail
            length = tail_len
        current.append(sent)
        length += len(sent) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks


def _read_pdf_pages(path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            pages.append((i, page.extract_text() or ""))
        except Exception:
            pages.append((i, ""))  # a single unreadable page shouldn't kill the run
    return pages


def load_chunks(directories: Iterable[Path], chunk_size: int, overlap: int) -> list[Chunk]:
    """Walk the given directories and return a flat list of Chunk objects."""
    files: list[Path] = []
    for d in directories:
        if d.exists():
            files.extend(sorted(d.glob("**/*.pdf")))
            files.extend(sorted(d.glob("**/*.txt")))

    chunks: list[Chunk] = []
    cid = 0
    for path in files:
        if path.suffix.lower() == ".pdf":
            units = _read_pdf_pages(path)                       # [(page, text), ...]
        else:
            units = [(None, path.read_text(encoding="utf-8", errors="ignore"))]
        for page, raw in units:
            for piece in chunk_text(raw, chunk_size, overlap):
                chunks.append(Chunk(text=piece, source=path.name, page=page, chunk_id=cid))
                cid += 1
    return chunks
