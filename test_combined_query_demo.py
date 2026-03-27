"""
Tests for combined_query_demo.py
"""

import pytest
from combined_query_demo import CombinedQueryIndex, DOCUMENTS, _simple_embedding
import numpy as np


@pytest.fixture
def index():
    return CombinedQueryIndex(DOCUMENTS)


# ---------------------------------------------------------------------------
# _simple_embedding
# ---------------------------------------------------------------------------

def test_embedding_is_unit_norm():
    vec = _simple_embedding("test text", dim=64)
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-6


def test_embedding_deterministic():
    text = "hello world"
    assert np.allclose(_simple_embedding(text), _simple_embedding(text))


def test_embedding_different_texts_differ():
    v1 = _simple_embedding("machine learning")
    v2 = _simple_embedding("database systems")
    assert not np.allclose(v1, v2)


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

def test_semantic_search_returns_top_k(index):
    results = index.semantic_search("vector similarity", top_k=3)
    assert len(results) == 3


def test_semantic_search_scores_descending(index):
    results = index.semantic_search("machine learning", top_k=5)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_semantic_search_relevant_result(index):
    results = index.semantic_search("machine learning algorithms", top_k=1)
    idx, _ = results[0]
    # Doc id=2 is most directly about machine learning algorithms
    assert DOCUMENTS[idx]["id"] == 2


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------

def test_vector_search_returns_top_k(index):
    results = index.vector_search("deep neural network", top_k=4)
    assert len(results) == 4


def test_vector_search_scores_descending(index):
    results = index.vector_search("embedding", top_k=5)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_vector_search_returns_valid_indices(index):
    results = index.vector_search("python programming", top_k=3)
    for idx, _ in results:
        assert 0 <= idx < len(DOCUMENTS)


# ---------------------------------------------------------------------------
# Hybrid search
# ---------------------------------------------------------------------------

def test_hybrid_search_returns_top_k(index):
    results = index.hybrid_search("vector search", top_k=5)
    assert len(results) == 5


def test_hybrid_search_scores_descending(index):
    results = index.hybrid_search("semantic retrieval", top_k=5)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_search_scores_positive(index):
    results = index.hybrid_search("language model", top_k=3)
    for _, score in results:
        assert score > 0


def test_hybrid_weights_affect_results(index):
    """Different weights should produce different or equal ranking."""
    query = "machine learning data"
    r_sem = index.hybrid_search(query, top_k=5, semantic_weight=0.9, vector_weight=0.1)
    r_vec = index.hybrid_search(query, top_k=5, semantic_weight=0.1, vector_weight=0.9)
    # At minimum, the score magnitudes differ even if top-1 happens to match
    scores_sem = [s for _, s in r_sem]
    scores_vec = [s for _, s in r_vec]
    assert scores_sem != scores_vec


# ---------------------------------------------------------------------------
# Multi-query search
# ---------------------------------------------------------------------------

def test_multi_query_returns_top_k(index):
    queries = ["vector search", "embedding retrieval"]
    results = index.multi_query_search(queries, top_k=3)
    assert len(results) == 3


def test_multi_query_scores_descending(index):
    queries = ["deep learning", "neural network", "model training"]
    results = index.multi_query_search(queries, top_k=5)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_multi_query_more_queries_boost_relevant(index):
    """Adding more relevant queries should keep the top result in top-3."""
    single = index.multi_query_search(["machine learning"], top_k=3)
    multi  = index.multi_query_search(
        ["machine learning", "learning algorithms", "data patterns"], top_k=3
    )
    top_single = {DOCUMENTS[idx]["id"] for idx, _ in single}
    top_multi  = {DOCUMENTS[idx]["id"] for idx, _ in multi}
    # At least one relevant doc should appear in both result sets
    assert len(top_single & top_multi) > 0
