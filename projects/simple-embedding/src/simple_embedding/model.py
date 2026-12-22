"""Count-based word embeddings: PPMI co-occurrence matrix + truncated SVD."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from .tokenizer import tokenize


class CountEmbeddings:
    """Learn word vectors from how often words appear near each other.

    Steps:
      1. Count co-occurrences inside a sliding window of `window` words.
      2. Turn counts into positive pointwise mutual information (PPMI): how much
         more often two words appear together than chance would predict.
      3. Compress the V x V PPMI matrix to V x `dim` with truncated SVD, so words
         used in similar contexts end up with similar vectors.
    """

    def __init__(
        self,
        dim: int = 32,
        window: int = 3,
        min_count: int = 1,
        context_power: float = 0.75,
    ) -> None:
        self.dim = dim
        self.window = window
        self.min_count = min_count
        self.context_power = context_power  # 0.75 smooths the context distribution

        self.vocab: list[str] = []
        self.word_to_idx: dict[str, int] = {}
        self.in_vectors = np.zeros((0, dim))
        self.idf = np.zeros(0)

    def __contains__(self, word: object) -> bool:
        return word in self.word_to_idx

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def fit(self, sentences: Iterable[str] | Iterable[Sequence[str]]) -> "CountEmbeddings":
        """Learn embeddings from sentences (strings or pre-tokenized lists)."""
        tokenized = [self._as_tokens(sentence) for sentence in sentences]
        tokenized = [tokens for tokens in tokenized if tokens]

        counts = Counter(word for tokens in tokenized for word in tokens)
        kept = [(word, count) for word, count in counts.items() if count >= self.min_count]
        kept.sort(key=lambda wc: (-wc[1], wc[0]))
        self.vocab = [word for word, _ in kept]
        self.word_to_idx = {word: i for i, word in enumerate(self.vocab)}

        cooc = self._cooccurrence(tokenized)
        ppmi = self._ppmi(cooc)

        # Truncated SVD: U * S^0.5 keeps the strongest `dim` latent dimensions.
        u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
        k = min(self.dim, len(s))
        self.dim = k
        self.in_vectors = u[:, :k] * np.sqrt(s[:k])

        # Inverse document frequency: rarer words weigh more in sentence vectors.
        df = np.zeros(self.vocab_size)
        for tokens in tokenized:
            for idx in {self.word_to_idx[w] for w in tokens if w in self.word_to_idx}:
                df[idx] += 1.0
        self.idf = np.log((1.0 + len(tokenized)) / (1.0 + df)) + 1.0
        return self

    def embedding(self, word: str) -> np.ndarray:
        """Return the learned vector for a word."""
        return self.in_vectors[self.word_to_idx[word]].copy()

    def most_similar(self, word: str, topn: int = 5) -> list[tuple[str, float]]:
        """Return the `topn` nearest words by cosine similarity, with scores."""
        idx = self.word_to_idx[word]
        norms = np.linalg.norm(self.in_vectors, axis=1)
        norms[norms == 0.0] = 1.0
        unit = self.in_vectors / norms[:, None]
        sims = unit @ unit[idx]
        order = np.argsort(-sims, kind="stable")
        results: list[tuple[str, float]] = []
        for i in order:
            if int(i) == idx:
                continue
            results.append((self.vocab[int(i)], float(sims[int(i)])))
            if len(results) == topn:
                break
        return results

    @staticmethod
    def _as_tokens(sentence: str | Sequence[str]) -> list[str]:
        if isinstance(sentence, str):
            return tokenize(sentence)
        return [str(word).lower() for word in sentence]

    def _cooccurrence(self, tokenized: list[list[str]]) -> np.ndarray:
        """Symmetric window counts: cooc[a, b] = times a and b appear within `window`."""
        cooc = np.zeros((self.vocab_size, self.vocab_size))
        for tokens in tokenized:
            ids = [self.word_to_idx[w] for w in tokens if w in self.word_to_idx]
            for i, center in enumerate(ids):
                start = max(0, i - self.window)
                stop = min(len(ids), i + self.window + 1)
                for j in range(start, stop):
                    if j != i:
                        cooc[center, ids[j]] += 1.0
        return cooc

    def _ppmi(self, cooc: np.ndarray) -> np.ndarray:
        """Positive PMI: log( P(w, c) / (P(w) * P(c)^0.75 smoothed) ), clipped at 0."""
        row = cooc.sum(axis=1, keepdims=True)
        col = cooc.sum(axis=0, keepdims=True)
        col_smoothed = col**self.context_power
        smoothed_total = col_smoothed.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(cooc * smoothed_total / (row * col_smoothed))
        return np.nan_to_num(np.maximum(pmi, 0.0), nan=0.0, posinf=0.0, neginf=0.0)
