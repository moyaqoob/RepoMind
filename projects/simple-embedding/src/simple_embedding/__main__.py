"""Fit embeddings on the bundled corpus and show what they learned."""

from __future__ import annotations

from .corpus import CORPUS, DOCUMENTS
from .model import CountEmbeddings
from .search import semantic_search


def main() -> None:
    model = CountEmbeddings(dim=32, window=3).fit(CORPUS.splitlines())
    print(f"vocabulary: {model.vocab_size} words | dim: {model.dim}")
    print()

    print("nearest neighbours:")
    for word in ("dog", "king", "rain", "code", "train", "bread"):
        neighbours = ", ".join(f"{w} ({s:.2f})" for w, s in model.most_similar(word, topn=5))
        print(f"  {word:>6} -> {neighbours}")
    print()

    for query in ("a pet that barks", "the royal family in the castle", "cold snow and rain"):
        print(f"search: {query!r}")
        for _, doc, score in semantic_search(model, DOCUMENTS, query, top_k=2):
            print(f"  {score:.2f}  {doc}")
        print()


if __name__ == "__main__":
    main()
