"""Rerank retrieved chunks with a cross-encoder.

Scores each (question, code) pair with BAAI/bge-reranker-v2-m3 and keeps
the top 10. Unload Nomic before the first score so both models are not
resident together.
"""

from __future__ import annotations

from FlagEmbedding import FlagReranker

from ingest.embed import unload_embed_model

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
_MODEL: FlagReranker | None = None


def _model() -> FlagReranker:
    global _MODEL
    if _MODEL is None:
        unload_embed_model()
        _MODEL = FlagReranker(MODEL_NAME, use_fp16=False)
    return _MODEL


def unload_reranker() -> None:
    global _MODEL
    _MODEL = None


def score_chunks(question: str, chunks: list[dict]) -> list[float]:
    pairs = [(question, chunk["code"]) for chunk in chunks]
    scores = _model().compute_score(pairs)
    if isinstance(scores, float):
        return [scores]
    return [float(score) for score in scores]


def rerank(question: str, chunks: list[dict], top_k: int = 10) -> list[dict]:
    if not chunks:
        return []
    scored = []
    for chunk, score in zip(chunks, score_chunks(question, chunks), strict=True):
        item = dict(chunk)
        item["rerank"] = score
        scored.append(item)
    scored.sort(key=lambda item: item["rerank"], reverse=True)
    return scored[:top_k]
