# simple-embedding

Word embeddings from scratch in a few hundred lines of NumPy: count-based word vectors (PPMI + SVD), cosine similarity, and semantic search over sentence vectors. No ML frameworks, no downloads — a small bundled corpus is included so it runs out of the box in under a second.

## What's inside

| Piece | File | Idea |
| --- | --- | --- |
| Tokenizer | `tokenizer.py` | Lowercase and split text into alphanumeric words. |
| Model | `model.py` | Count how often words appear within `window` words of each other, turn counts into positive pointwise mutual information (how much more often two words co-occur than chance), then compress the V×V matrix to V×`dim` with truncated SVD. Words used in similar contexts end up with similar vectors. |
| Similarity | `similarity.py` | Cosine similarity between two vectors. |
| Search | `search.py` | A sentence vector is the IDF-weighted mean of its known word vectors (rare words count more, so "the" doesn't drown out the meaning). Rank documents by cosine similarity to the query. |
| Demo | `__main__.py` | Fits on the bundled corpus and prints nearest neighbours and search results. |

This is the classic count-based counterpart to word2vec/GloVe. It is deterministic, has no learning rate to tune, and works on tiny corpora.

## Quickstart

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/) (or plain `pip`).

Part of the [RepoMind](../../README.md) monorepo.

```bash
cd projects/simple-embedding   # from the RepoMind repo root
uv venv
uv pip install -e . pytest
.venv\Scripts\python -m simple_embedding   # Windows
# .venv/bin/python -m simple_embedding     # macOS / Linux
```

Run the tests:

```bash
.venv\Scripts\python -m pytest -q
```

## Usage

```python
from simple_embedding import CORPUS, DOCUMENTS, CountEmbeddings, cosine_similarity, semantic_search

model = CountEmbeddings(dim=32, window=3).fit(CORPUS.splitlines())

model.embedding("dog")                # numpy vector of shape (32,); dim is capped at vocabulary size
model.most_similar("king", topn=3)    # [('prince', 0.94), ('became', 0.91), ('father', 0.87)]
cosine_similarity(model.embedding("dog"), model.embedding("cat"))  # 0.715

semantic_search(model, DOCUMENTS, "a pet that barks", top_k=1)
# [(6, 'the kitten slept on the sofa next to the loyal pet dog', 0.74)]
```

Any list of sentences works; the bundled `CORPUS` is just a quick demo. `model.embedding(word)` raises `KeyError` for words that were not seen with `min_count` or more occurrences.

## How it works

1. **Co-occurrence.** For every word, count the words around it: within 3 positions to the left or right in the same sentence.
2. **PPMI.** `PPMI(w, c) = max(0, log( P(w, c) / (P(w) · P(c)^0.75) ))`. The 0.75 exponent smooths the context distribution so rare context words don't dominate.
3. **SVD.** Keep the top `dim` singular vectors, scaled by `sqrt(singular value)`. This is a low-rank summary of which words share contexts.
4. **Search.** Embed a sentence by averaging its word vectors weighted by IDF, then compare with cosine similarity.

On the bundled toy corpus (122 sentences, ~900 tokens across six topics), expect rough but sensible neighbours: `king → prince`, `train → station`, `code → write, engineers`, and search queries land on the matching topic.

## Limitations

This is a learning project, not a production embedder: no subword handling (unknown words are ignored), no context-order or syntactic information, vectors are only as good as the corpus (a hundred sentences give noisy neighbours), `dim` is capped at the vocabulary size, and sentence vectors are a weighted average of word vectors, so word order is lost.
