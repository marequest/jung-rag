"""The RAG pipeline: retrieve -> (rerank) -> assemble prompt -> generate.

answer() returns the response plus the exact passages used, similarity scores,
latency, token usage and an estimated cost -- everything you need to talk about
the system honestly in an interview.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import config
from embeddings import Embedder, Reranker
from store import VectorStore

SYSTEM_PROMPT = (
    "You are a careful research assistant answering questions about the works of "
    "C. G. Jung. Answer ONLY using the numbered context passages provided. "
    "Cite the passages you use inline like [1], [2]. If the answer is not contained "
    "in the context, say you could not find it in the indexed material rather than "
    "falling back on outside knowledge. Be precise and concise."
)


@dataclass
class RagResult:
    question: str
    answer: str
    sources: list[dict]
    abstained: bool = False
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float = 0.0


class RagPipeline:
    def __init__(self) -> None:
        self.store, self.meta = VectorStore.load(config.INDEX_DIR)
        # Guard against querying an index built with a different embedding model.
        if self.meta.get("embedding_model") != config.EMBEDDING_MODEL:
            raise SystemExit(
                f"Index was built with '{self.meta.get('embedding_model')}' but config "
                f"says '{config.EMBEDDING_MODEL}'. Rebuild it: python ingest.py"
            )
        self.embedder = Embedder(config.EMBEDDING_MODEL, config.QUERY_PREFIX)
        self.reranker = Reranker(config.RERANKER_MODEL) if config.USE_RERANKER else None

    def retrieve(self, question: str) -> list[dict]:
        qvec = self.embedder.embed_query(question)
        candidates = self.store.search(qvec, config.RETRIEVE_K)
        if self.reranker and candidates:
            rscores = self.reranker.rerank(question, [c["text"] for c in candidates])
            for c, s in zip(candidates, rscores):
                c["rerank_score"] = s
            candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        return candidates[: config.TOP_K]

    def build_context(self, passages: list[dict]) -> str:
        blocks = []
        for n, p in enumerate(passages, start=1):
            loc = p["source"] + (f", p.{p['page']}" if p.get("page") else "")
            blocks.append(f"[{n}] (source: {loc})\n{p['text']}")
        return "\n\n".join(blocks)

    def _call_llm(self, question: str, context: str) -> tuple[str, int, int]:
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        msg = client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=config.MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"Context passages:\n\n{context}\n\nQuestion: {question}",
            }],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        return text, msg.usage.input_tokens, msg.usage.output_tokens

    def answer(self, question: str) -> RagResult:
        start = time.time()
        passages = self.retrieve(question)

        # Confidence gate on the bi-encoder cosine (bounded and interpretable).
        best_cosine = max((p["score"] for p in passages), default=0.0)
        if not passages or best_cosine < config.MIN_SCORE:
            return RagResult(
                question=question,
                answer="I couldn't find this in the indexed material.",
                sources=passages,
                abstained=True,
                latency_s=time.time() - start,
            )

        context = self.build_context(passages)
        text, in_tok, out_tok = self._call_llm(question, context)
        cost = (
            in_tok / 1_000_000 * config.PRICE_PER_MTOK["input"]
            + out_tok / 1_000_000 * config.PRICE_PER_MTOK["output"]
        )
        return RagResult(
            question=question,
            answer=text,
            sources=passages,
            latency_s=time.time() - start,
            input_tokens=in_tok,
            output_tokens=out_tok,
            est_cost_usd=cost,
        )
