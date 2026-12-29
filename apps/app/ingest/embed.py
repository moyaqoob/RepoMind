"""Embed each chunk twice with Nomic: once for the code, once for the summary.

Loads nomic-ai/nomic-embed-text-v1.5 through SentenceTransformer. Documents use
the search_document prefix. Queries use search_query.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from ingest.chunk import chunk_repo
from ingest.summarize import summarize_chunks

BATCH_SIZE = 8
_MODEL: SentenceTransformer | None = None


def _model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        load_dotenv()
        name = os.environ.get("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5")
        _MODEL = SentenceTransformer(name)
    return _MODEL


def embed_texts(texts: list[str], prefix: str = "search_document") -> list[list[float]]:
    model = _model()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = [f"{prefix}: {text}" for text in texts[start : start + BATCH_SIZE]]
        encoded = model.encode(batch, normalize_embeddings=True)
        vectors.extend([row.tolist() for row in encoded])
        print(f"embedded {min(start + BATCH_SIZE, len(texts))}/{len(texts)}", flush=True)
    return vectors


def embed_query(query: str) -> list[float]:
    return embed_texts([query], prefix="search_query")[0]


def unload_embed_model() -> None:
    global _MODEL
    _MODEL = None


def embed_chunks(chunks: list[dict]) -> list[dict]:
    code_vectors = embed_texts([chunk["code"] for chunk in chunks])
    summary_vectors = embed_texts([chunk.get("summary", "") for chunk in chunks])
    embedded = []
    for chunk, code_vector, summary_vector in zip(
        chunks, code_vectors, summary_vectors, strict=True
    ):
        item = dict(chunk)
        item["code_embedding"] = code_vector
        item["summary_embedding"] = summary_vector
        embedded.append(item)
    return embedded


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    embedded = embed_chunks(summarize_chunks(chunk_repo(root)))
    dim = len(embedded[0]["code_embedding"]) if embedded else 0
    for item in embedded[:5]:
        print(f"{item['symbol']:24} dim={dim}")
    print(f"{len(embedded)} chunks with two vectors")


if __name__ == "__main__":
    main()
