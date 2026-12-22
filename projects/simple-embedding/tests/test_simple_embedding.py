from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from simple_embedding import (
    CORPUS,
    DOCUMENTS,
    CountEmbeddings,
    cosine_similarity,
    embed_text,
    semantic_search,
    tokenize,
)


@pytest.fixture(scope="module")
def model() -> CountEmbeddings:
    return CountEmbeddings(dim=32, window=3).fit(CORPUS.splitlines())


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("The Dog, a Cat! 42") == ["the", "dog", "a", "cat", "42"]


def test_cosine_similarity_basics() -> None:
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)
    assert cosine_similarity(np.zeros(2), np.array([1.0, 0.0])) == 0.0


def test_vocabulary_is_ordered_by_frequency(model: CountEmbeddings) -> None:
    frequencies = Counter(word for line in CORPUS.splitlines() for word in tokenize(line))
    counts = [frequencies[word] for word in model.vocab]
    assert counts == sorted(counts, reverse=True)
    assert model.vocab_size == len(model.vocab) == len(set(model.vocab))
    assert "the" in model and "zzz_unknown" not in model


def test_min_count_and_dim_are_respected() -> None:
    model = CountEmbeddings(dim=3, min_count=2).fit(["the cat sat", "the dog sat", "a cat ran"])
    assert "ran" not in model  # appears once
    assert "cat" in model
    assert model.in_vectors.shape == (model.vocab_size, 3)
    assert np.isfinite(model.in_vectors).all()


def test_related_words_are_closer_than_unrelated_words(model: CountEmbeddings) -> None:
    pairs = [
        ("dog", "cat", "code"),
        ("king", "queen", "bread"),
        ("sun", "rain", "train"),
        ("cat", "kitten", "train"),
        ("train", "station", "soup"),
        ("code", "write", "bread"),
    ]
    for a, b, unrelated in pairs:
        assert a in model and b in model and unrelated in model
        related = cosine_similarity(model.embedding(a), model.embedding(b))
        other = cosine_similarity(model.embedding(a), model.embedding(unrelated))
        assert related > other, (a, b, unrelated, related, other)


def test_most_similar_excludes_query_word_and_sorts_by_score(model: CountEmbeddings) -> None:
    neighbours = model.most_similar("dog", topn=5)
    assert len(neighbours) == 5
    assert "dog" not in [word for word, _ in neighbours]
    scores = [score for _, score in neighbours]
    assert scores == sorted(scores, reverse=True)


def test_embed_text_pools_known_words(model: CountEmbeddings) -> None:
    assert np.allclose(embed_text(model, "dog"), model.embedding("dog"))
    assert np.allclose(embed_text(model, "zzz_unknown"), np.zeros(model.dim))
    known = embed_text(model, "loyal dog")
    dog, loyal = model.word_to_idx["dog"], model.word_to_idx["loyal"]
    weights = np.array([model.idf[dog], model.idf[loyal]])
    expected = weights @ np.stack([model.embedding("dog"), model.embedding("loyal")]) / weights.sum()
    assert np.allclose(known, expected)


def test_semantic_search_finds_the_matching_topic(model: CountEmbeddings) -> None:
    results = semantic_search(model, DOCUMENTS, "a pet dog that barks", top_k=3)
    assert len(results) == 3
    scores = [score for _, _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert "dog" in results[0][1] or "kitten" in results[0][1]

    royal = semantic_search(model, DOCUMENTS, "the king and queen on the throne", top_k=1)
    assert "king" in royal[0][1]

    weather = semantic_search(model, DOCUMENTS, "dark clouds and cold rain", top_k=1)
    assert "rain" in weather[0][1]
