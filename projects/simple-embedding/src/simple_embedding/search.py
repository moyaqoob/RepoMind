"""Sentence embeddings by averaging word vectors, plus a tiny semantic search."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .model import CountEmbeddings
from .similarity import cosine_similarity
from .tokenizer import tokenize


def embed_text(model: CountEmbeddings, text: str) -> np.ndarray:
    """IDF-weighted mean of the known word vectors (zero vector if no word is known).

    Weighting by rarity keeps common words like "the" from drowning out the
    words that actually carry the meaning.
    """
    ids = [model.word_to_idx[w] for w in tokenize(text) if w in model.word_to_idx]
    if not ids:
        return np.zeros(model.dim)
    weights = model.idf[ids]
    return weights @ model.in_vectors[ids] / weights.sum()


def semantic_search(
    model: CountEmbeddings,
    documents: Sequence[str],
    query: str,
    top_k: int = 3,
) -> list[tuple[int, str, float]]:
    """Return the `top_k` documents most similar to `query`, best first.

    Each result is (index in `documents`, document, cosine similarity).
    """
    query_vector = embed_text(model, query)
    scored = [
        (i, doc, cosine_similarity(query_vector, embed_text(model, doc)))
        for i, doc in enumerate(documents)
    ]
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:top_k]
