"""Run the ingest pipeline: walk, chunk, summarize, embed, store.

Reads a repo and writes Qdrant vectors plus a Tantivy word index under data/.
"""

from __future__ import annotations

import sys

from ingest.chunk import chunk_repo
from ingest.embed import embed_chunks
from ingest.store import store_chunks
from ingest.summarize import summarize_chunks


def ingest(root: str) -> int:
    chunks = chunk_repo(root)
    chunks = summarize_chunks(chunks)
    chunks = embed_chunks(chunks)
    store_chunks(chunks)
    return len(chunks)


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    count = ingest(root)
    print(f"stored {count} chunks")


if __name__ == "__main__":
    main()
