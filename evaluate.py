"""Evaluate the system.

Retrieval mode (default, FREE -- embeddings only):
    python evaluate.py
Full mode (also generates answers and runs an LLM-as-judge -- uses the API):
    python evaluate.py --full

Retrieval metrics use a keyword proxy: a question counts as a "hit" if any of
its expected keywords appears in a retrieved chunk. This is cheap and fully
reproducible, but coarse -- the LLM-as-judge in --full mode complements it by
rating whether the *generated answer* is actually grounded in the context.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import config
from rag import RagPipeline

QUESTIONS = json.loads(
    (Path(__file__).parent / "eval_questions.json").read_text(encoding="utf-8")
)


def keyword_hit_rank(chunks: list[dict], keywords: list[str]) -> int | None:
    """1-based rank of the first chunk containing any expected keyword, else None."""
    for rank, c in enumerate(chunks, start=1):
        text = c["text"].lower()
        if any(kw.lower() in text for kw in keywords):
            return rank
    return None


def judge(question: str, answer: str, context: str) -> dict:
    """Ask the model to rate faithfulness & relevance 1-5, return parsed JSON."""
    import anthropic
    client = anthropic.Anthropic()
    prompt = (
        "Rate the ANSWER against the CONTEXT and QUESTION.\n"
        'Return ONLY JSON: {"faithfulness": 1-5, "relevance": 1-5}. '
        "faithfulness = is every claim supported by the context (5 = fully grounded). "
        "relevance = does it address the question.\n\n"
        f"QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    msg = client.messages.create(
        model=config.LLM_MODEL, max_tokens=100,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = "".join(b.text for b in msg.content if b.type == "text").strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    # The model often appends a prose justification after the JSON (and may add a
    # ```json fence), so parsing the whole string fails. Grab the first {...} object.
    match = re.search(r"\{[^{}]*\}", raw)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    return {"faithfulness": None, "relevance": None}


def main() -> None:
    full = "--full" in sys.argv
    rag = RagPipeline()

    hits = 0
    rr_sum = 0.0
    faith, rel, lat = [], [], []
    tok_in = tok_out = 0
    cost = 0.0

    mode = "full: retrieval + generation + judge" if full else "retrieval only"
    print(f"Evaluating {len(QUESTIONS)} questions ({mode})...\n")

    for item in QUESTIONS:
        q, kws = item["question"], item["expected_keywords"]
        retrieved = rag.retrieve(q)
        rank = keyword_hit_rank(retrieved, kws)
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
        status = f"hit@{rank}" if rank else "MISS"
        line = f"[{status:>7}] {q}"

        if full:
            res = rag.answer(q)
            lat.append(res.latency_s)
            tok_in += res.input_tokens
            tok_out += res.output_tokens
            cost += res.est_cost_usd
            if not res.abstained:
                ctx = rag.build_context(res.sources)
                scores = judge(q, res.answer, ctx)
                if scores.get("faithfulness"):
                    faith.append(scores["faithfulness"])
                if scores.get("relevance"):
                    rel.append(scores["relevance"])
                line += f"  | faith {scores.get('faithfulness')}/5 rel {scores.get('relevance')}/5"
        print(line)

    n = len(QUESTIONS)
    print("\n" + "=" * 60)
    print(f"Retrieval hit-rate : {hits}/{n} = {hits / n:.0%}")
    print(f"Mean reciprocal rank: {rr_sum / n:.3f}")
    if full:
        if faith:
            print(f"Avg faithfulness   : {sum(faith) / len(faith):.2f}/5")
        if rel:
            print(f"Avg relevance      : {sum(rel) / len(rel):.2f}/5")
        if lat:
            print(f"Avg latency        : {sum(lat) / len(lat):.2f}s")
        print(f"Tokens             : {tok_in} in / {tok_out} out")
        print(f"Estimated cost     : ~${cost:.4f}")
    print("=" * 60)

    out = {
        "n": n,
        "hit_rate": hits / n,
        "mrr": rr_sum / n,
        "embedding_model": config.EMBEDDING_MODEL,
        "reranker": config.RERANKER_MODEL if config.USE_RERANKER else None,
    }
    if full:
        out.update({
            "judged": len(faith),
            "avg_faithfulness": (sum(faith) / len(faith)) if faith else None,
            "avg_relevance": (sum(rel) / len(rel)) if rel else None,
            "avg_latency_s": (sum(lat) / len(lat)) if lat else None,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "est_cost_usd": cost,
        })
    Path("eval_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote eval_results.json")


if __name__ == "__main__":
    main()
