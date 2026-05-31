"""Interactive question-answering over the indexed corpus.

Usage:
    python cli.py                  # interactive loop
    python cli.py "your question"  # one-shot answer
"""
from __future__ import annotations

import sys

from rag import RagPipeline


def show(result) -> None:
    print("\n" + "=" * 70)
    print(result.answer.strip())
    print("-" * 70)
    if result.sources:
        print("Sources:")
        for n, s in enumerate(result.sources, start=1):
            loc = s["source"] + (f", p.{s['page']}" if s.get("page") else "")
            score = s.get("rerank_score", s.get("score"))
            print(f"  [{n}] {loc}  (score {score:.3f})")
    if not result.abstained:
        print(f"\n{result.latency_s:.2f}s | "
              f"{result.input_tokens}+{result.output_tokens} tok | "
              f"~${result.est_cost_usd:.4f}")
    print("=" * 70)


def main() -> None:
    print("Loading models and index...")
    rag = RagPipeline()

    if len(sys.argv) > 1:                       # one-shot mode
        show(rag.answer(" ".join(sys.argv[1:])))
        return

    print("Ready. Ask a question about Jung's work (type 'exit' to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", ":q"}:
            break
        if q:
            show(rag.answer(q))


if __name__ == "__main__":
    main()
