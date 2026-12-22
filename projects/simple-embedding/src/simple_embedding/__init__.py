"""Simple embeddings from scratch: count-based word vectors, cosine similarity, search."""

from .corpus import CORPUS, DOCUMENTS
from .model import CountEmbeddings
from .search import embed_text, semantic_search
from .similarity import cosine_similarity
from .tokenizer import tokenize

__all__ = [
    "CORPUS",
    "DOCUMENTS",
    "CountEmbeddings",
    "cosine_similarity",
    "embed_text",
    "semantic_search",
    "tokenize",
]
