"""Run ingest or query from the app root.

python main.py ingest <repo>
python main.py query <question>
python main.py answer <question>
"""

from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"ingest", "query", "answer"}:
        print("usage: python main.py ingest <repo>")
        print("       python main.py query <question>")
        print("       python main.py answer <question>")
        return

    command = sys.argv[1]
    rest = sys.argv[2:]

    if command == "ingest":
        from ingest.ingest import ingest

        root = rest[0] if rest else "."
        print(f"stored {ingest(root)} chunks")
        return

    if command == "query":
        from query.query import search
        from query.rerank import rerank, unload_reranker

        question = " ".join(rest) or "how does zector search"
        hits = rerank(question, search(question, top_k=50), top_k=10)
        unload_reranker()
        for hit in hits:
            print(
                f"{hit['rerank']:.4f}  {hit['symbol']:24} {hit['path']}:{hit['start_line']}-{hit['end_line']}"
            )
        return

    from query.graph import run

    question = " ".join(rest) or "How does zector search?"
    print(run(question))


if __name__ == "__main__":
    main()
