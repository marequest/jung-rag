# Jungian RAG — Retrieval-Augmented Q&A over the works of C. G. Jung

A retrieval-augmented generation (RAG) system, **built from scratch in Python**, that
answers questions about the writings of C. G. Jung and **cites the exact passages** it used.
No RAG framework — chunking, embedding, the vector store, retrieval, reranking, and the
prompt assembly are all implemented here so the moving parts are visible and explainable.

> **Personal project**, built to deepen my AI-engineering skills (retrieval, embeddings,
> evaluation). It is not derived from production work. The corpus is **not** included —
> see [Data & licensing](#data--licensing).

---

## The problem

Jung's collected writings run to thousands of pages of dense, interlinked prose, where the
same term (*shadow*, *self*, *anima*) carries a specific technical meaning and an argument
can unfold across many pages. Plain keyword search fails on this: ask "what is individuation?"
and you want the passages that *explain the concept*, not every page where the word happens
to appear. This project builds semantic retrieval over the corpus and grounds an LLM's answers
in the retrieved text, with citations so any claim can be traced back to a source page.

## How it works (one paragraph)

Documents are read page-by-page and split into overlapping, sentence-aware chunks. Each chunk
is embedded locally with a [bge](https://huggingface.co/BAAI/bge-base-en-v1.5) model and stored
in a small NumPy vector store. At query time the question is embedded, the top candidates are
pulled by cosine similarity, a **cross-encoder reranker** re-scores them for precision, and the
best passages are assembled into a prompt for the LLM, which answers **only** from that context
and cites it. If nothing clears a similarity threshold, the system **abstains** instead of guessing.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (offline, free)"]
        A[PDF / TXT] --> B[Chunk<br/>sentence-aware + overlap]
        B --> C[Embed locally<br/>bge-base-en-v1.5]
        C --> D[(NumPy<br/>vector store)]
    end
    subgraph Query["Query time"]
        Q[Question] --> E[Embed query]
        E --> F[Cosine top-k]
        D --> F
        F --> G[Cross-encoder<br/>rerank]
        G --> H{Best score<br/>&ge; threshold?}
        H -- no --> I[Abstain]
        H -- yes --> J[Assemble prompt<br/>+ numbered context]
        J --> K[LLM answer<br/>with citations]
    end
```

## Key engineering decisions

These are the parts worth asking me about:

- **Two-stage retrieval (bi-encoder → cross-encoder).** A fast bi-encoder pulls ~20 candidates;
  a slower, more accurate cross-encoder reranks them down to the 5 sent to the LLM. You get
  recall from the first stage and precision from the second without reranking the whole corpus.
- **Sentence-aware chunking with overlap.** Fixed-size character chunks routinely cut an argument
  in half. Chunks here grow to a target size on sentence boundaries and carry an overlap so context
  isn't lost at the seams.
- **Abstention on low confidence.** The bi-encoder cosine (bounded, interpretable) gates generation:
  below `MIN_SCORE` the system says it can't find the answer. This is what stops a RAG system from
  confidently hallucinating on out-of-scope questions. (The score printed next to each cited source is
  the cross-encoder *rerank* score, on a different scale than the cosine the gate uses — don't compare them directly.)
- **Local, zero-cost indexing.** Embeddings run on-device, so building and rebuilding the index costs
  nothing and needs no API key; only generation hits the paid API.
- **An evaluation harness, not vibes.** Retrieval is measured (hit-rate, MRR) and answers can be scored
  by an LLM-as-judge for faithfulness and relevance — see [Evaluation](#evaluation).
- **Model choices are swappable on purpose.** Embedding/reranker/LLM are all set in `config.py`.
  The embedding-model landscape shifts every few months, so the durable asset is the eval harness that
  lets you re-test a new model on *your* data rather than trusting a leaderboard.

---

## Run it yourself

**Prerequisites:** Python 3.10+ and Git. Check with `python --version`.

### 1. Get the code and create a virtual environment

```bash
git clone https://github.com/marequest/jung-rag.git
cd jung-rag
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> This pulls in PyTorch and is a large download (hundreds of MB). CPU-only is fine — no GPU needed.

### 3. Add your API key

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Open `.env` and paste your Anthropic key (get one at <https://console.anthropic.com> → API Keys).

### 4. Add documents

Drop your Jung PDFs (or `.txt` files) into **`data/raw/`**. They are gitignored and never committed.
**No files yet? Skip this step** — the included synthetic sample lets everything run so you can see the
pipeline work before adding the real corpus.

### 5. Build the index (free, local)

```bash
python ingest.py
```

The first run downloads the embedding model. Indexing prints chunk counts and writes the index to `index/`.

> Embedding *all* of Jung's volumes can mean tens of thousands of chunks and take a while on CPU. For a
> faster first pass, set `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` and `QUERY_PREFIX=` in `.env`.

### 6. Ask questions

```bash
python cli.py                         # interactive
python cli.py "What is the shadow?"   # one-shot
```

Each answer prints its cited sources (with page numbers) plus latency, token count, and estimated cost.

### 7. Evaluate (optional)

```bash
python evaluate.py          # retrieval metrics only (free)
python evaluate.py --full   # also generate answers + LLM-as-judge (uses the API)
```

---

## Evaluation

`eval_questions.json` holds questions about core Jungian concepts, each with expected keywords.

- **Retrieval metrics (free):** *hit-rate* — did a retrieved chunk contain an expected keyword — and
  *MRR* (mean reciprocal rank), rewarding the right passage ranking higher. This is a deliberately simple,
  reproducible **keyword proxy**: cheap and consistent, but it can't tell whether the *answer* was good.
- **Answer quality (`--full`):** an LLM-as-judge rates each answer 1–5 for **faithfulness** (is every claim
  grounded in the retrieved context?) and **relevance** (does it address the question?). This catches the
  thing the keyword proxy misses.

Both are coarse on their own and stronger together — and being explicit about a metric's limits is itself
part of doing evaluation honestly.

Indexed corpus for this run: three volumes — *The Archetypes and the Collective Unconscious*
(Vol 9i), *The Development of Personality*, and *The Undiscovered Self* — for **1,672 chunks**.
Measured with `python evaluate.py --full` over 12 questions (retrieval + LLM-as-judge).

| Metric | Value |
|---|---|
| Documents / chunks indexed | 3 volumes / 1,672 chunks |
| Embedding model | `BAAI/bge-base-en-v1.5` (768-dim) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Retrieval hit-rate | 100% (12/12) |
| Mean reciprocal rank | 1.000 |
| Avg faithfulness (LLM judge) | 5.0 / 5 |
| Avg relevance (LLM judge) | 4.5 / 5 |
| Avg latency / query | 3.2 s |
| Avg cost / query | ~$0.0028 (Claude Haiku) |

**Reading these numbers.** Retrieval is perfect on this question set, and **faithfulness is 5/5 —
the system never asserts a claim outside the retrieved passages.** The informative signal is
*relevance at 4.5*: that gap is not a retrieval failure, it's the harness correctly surfacing
**gaps in the corpus.** Questions whose source material lives in volumes not in this index score
lower — introversion/extraversion (*Psychological Types*, Vol 6) and synchronicity (largely Vol 8) —
while concepts the indexed volumes cover well (shadow, anima, individuation, the Self) score 5/5.
Adding those volumes to `data/raw/` and re-running `ingest.py` would lift the score. That is the
eval doing its job: measuring quality on *this* corpus rather than trusting a leaderboard.

## Limitations & future work

- **Scanned PDFs** yield no text with `pypdf`. Add an OCR pass (`pytesseract` + `pdf2image`) for image-only scans.
- **Chunks don't cross page boundaries**, so an argument spanning a page break can be split. Document-level
  chunking with a page-offset map would fix this.
- **Dense vectors only.** Adding lexical search (BM25) for a hybrid retriever would help on exact terms and names.
- **The keyword-proxy eval is coarse.** A small hand-labelled gold set (question → correct page) would give
  real precision/recall on retrieval.
- **Brute-force search** is fine here but won't scale past a few hundred thousand chunks — swap in FAISS or a
  vector DB at that point.

## Tech stack

Python · sentence-transformers (`bge-base-en-v1.5`, `ms-marco-MiniLM` cross-encoder) · NumPy vector store
(from scratch) · pypdf · Anthropic Claude API for generation.

## Data & licensing

The code is yours to read and run. **The corpus is intentionally not included**: Jung's works are still under
copyright, so redistributing them would be infringement. You supply your own copies locally in `data/raw/`
(gitignored), and they are used only on your machine for indexing. Add a `LICENSE` file (MIT is a sensible default)
to cover the code itself.
