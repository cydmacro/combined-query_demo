"""
Combined Query Demo: Multi-Semantic and Vector Query Example
多语义和向量查询示例

This demo illustrates how to combine semantic (keyword/TF-IDF) search
and vector (embedding-based) search into a unified hybrid retrieval system.
"""

import math
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple


# ---------------------------------------------------------------------------
# Sample document corpus
# ---------------------------------------------------------------------------

DOCUMENTS = [
    {
        "id": 1,
        "text": "Python is a popular programming language for data science and machine learning",
    },
    {
        "id": 2,
        "text": "Machine learning uses algorithms to learn patterns from data automatically",
    },
    {
        "id": 3,
        "text": "Vector databases store and retrieve high-dimensional embedding data efficiently",
    },
    {
        "id": 4,
        "text": "Natural language processing helps computers understand and generate human text",
    },
    {
        "id": 5,
        "text": "Deep learning models use neural networks with many layers to solve complex tasks",
    },
    {
        "id": 6,
        "text": "Semantic search finds results based on meaning rather than exact keyword matching",
    },
    {
        "id": 7,
        "text": "Hybrid search combines keyword search and vector similarity for better recall",
    },
    {
        "id": 8,
        "text": "Retrieval-Augmented Generation (RAG) uses retrieved documents to improve LLM answers",
    },
    {
        "id": 9,
        "text": "Cosine similarity measures the angle between two vectors to find similar items",
    },
    {
        "id": 10,
        "text": "Embeddings are dense vector representations that capture semantic meaning of text",
    },
]


# ---------------------------------------------------------------------------
# Simple deterministic pseudo-embeddings
# (In production, replace with a real model such as sentence-transformers)
# ---------------------------------------------------------------------------

def _simple_embedding(text: str, dim: int = 64) -> np.ndarray:
    """
    Create a deterministic pseudo-embedding from text by hashing each word.
    This is purely illustrative; substitute a real embedding model in practice.
    """
    vec = np.zeros(dim)
    for i, ch in enumerate(text.lower()):
        vec[i % dim] += ord(ch) * math.sin(i + 1)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

class CombinedQueryIndex:
    """
    An in-memory index that supports:
      1. Semantic / keyword search via TF-IDF
      2. Vector search via cosine similarity on dense embeddings
      3. Hybrid search combining both via Reciprocal Rank Fusion (RRF)
    """

    def __init__(self, documents: List[Dict], embedding_dim: int = 64):
        self.documents = documents
        self.texts = [doc["text"] for doc in documents]

        # --- TF-IDF index for semantic/keyword search ---
        self.tfidf = TfidfVectorizer()
        self.tfidf_matrix = self.tfidf.fit_transform(self.texts)

        # --- Dense vector index ---
        self.vectors = np.array(
            [_simple_embedding(text, dim=embedding_dim) for text in self.texts]
        )

    # ------------------------------------------------------------------
    # Semantic search (TF-IDF)
    # ------------------------------------------------------------------

    def semantic_search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Return top-k (doc_index, score) pairs ranked by TF-IDF cosine similarity.
        """
        query_vec = self.tfidf.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # ------------------------------------------------------------------
    # Vector search (dense embeddings)
    # ------------------------------------------------------------------

    def vector_search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Return top-k (doc_index, score) pairs ranked by embedding cosine similarity.
        """
        query_vec = _simple_embedding(query, dim=self.vectors.shape[1])
        scores = cosine_similarity([query_vec], self.vectors).flatten()
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # ------------------------------------------------------------------
    # Hybrid search via Reciprocal Rank Fusion (RRF)
    # ------------------------------------------------------------------

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        semantic_weight: float = 0.5,
        vector_weight: float = 0.5,
        rrf_k: int = 60,
    ) -> List[Tuple[int, float]]:
        """
        Combine semantic and vector rankings using weighted Reciprocal Rank Fusion.

        RRF score for document d:
            rrf(d) = semantic_weight / (rrf_k + rank_semantic(d))
                   + vector_weight   / (rrf_k + rank_vector(d))

        Args:
            query:           The search query.
            top_k:           Number of results to return.
            semantic_weight: Weight applied to the semantic ranking.
            vector_weight:   Weight applied to the vector ranking.
            rrf_k:           RRF constant (default 60 per the original paper).

        Returns:
            List of (doc_index, rrf_score) sorted by descending score.
        """
        semantic_results = self.semantic_search(query, top_k=len(self.documents))
        vector_results = self.vector_search(query, top_k=len(self.documents))

        # Map doc_index -> 1-based rank
        semantic_rank = {idx: rank + 1 for rank, (idx, _) in enumerate(semantic_results)}
        vector_rank   = {idx: rank + 1 for rank, (idx, _) in enumerate(vector_results)}

        all_indices = set(semantic_rank) | set(vector_rank)
        rrf_scores: Dict[int, float] = {}
        for idx in all_indices:
            s_rank = semantic_rank.get(idx, len(self.documents) + 1)
            v_rank = vector_rank.get(idx, len(self.documents) + 1)
            rrf_scores[idx] = (
                semantic_weight / (rrf_k + s_rank)
                + vector_weight / (rrf_k + v_rank)
            )

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # ------------------------------------------------------------------
    # Multi-query hybrid search
    # ------------------------------------------------------------------

    def multi_query_search(
        self,
        queries: List[str],
        top_k: int = 5,
        semantic_weight: float = 0.5,
        vector_weight: float = 0.5,
    ) -> List[Tuple[int, float]]:
        """
        Run multiple queries and merge their RRF scores.
        Useful when the user provides several phrasings of the same intent.

        Args:
            queries:          List of query strings.
            top_k:            Number of results to return.
            semantic_weight:  Weight for semantic ranking in each sub-query.
            vector_weight:    Weight for vector ranking in each sub-query.

        Returns:
            List of (doc_index, merged_rrf_score) sorted by descending score.
        """
        merged: Dict[int, float] = {}
        for query in queries:
            results = self.hybrid_search(
                query,
                top_k=len(self.documents),
                semantic_weight=semantic_weight,
                vector_weight=vector_weight,
            )
            for idx, score in results:
                merged[idx] = merged.get(idx, 0.0) + score

        ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # ------------------------------------------------------------------
    # Utility: print results
    # ------------------------------------------------------------------

    def format_results(
        self, ranked: List[Tuple[int, float]], label: str = "Results"
    ) -> None:
        print(f"\n{'=' * 60}")
        print(f"  {label}")
        print(f"{'=' * 60}")
        for rank, (idx, score) in enumerate(ranked, start=1):
            doc = self.documents[idx]
            print(f"  #{rank}  [id={doc['id']}]  score={score:.4f}")
            print(f"       {doc['text']}")
        print()


# ---------------------------------------------------------------------------
# Demo entry-point
# ---------------------------------------------------------------------------

def run_demo() -> None:
    print("\n" + "=" * 60)
    print("  Combined Query Demo: Multi-Semantic and Vector Search")
    print("  多语义和向量查询示例")
    print("=" * 60)

    index = CombinedQueryIndex(DOCUMENTS)

    # --- Example 1: single query, three search modes ---
    query = "vector similarity search"

    semantic_results = index.semantic_search(query, top_k=3)
    index.format_results(
        semantic_results, f"Semantic Search  |  query: '{query}'"
    )

    vector_results = index.vector_search(query, top_k=3)
    index.format_results(
        vector_results, f"Vector Search    |  query: '{query}'"
    )

    hybrid_results = index.hybrid_search(query, top_k=3)
    index.format_results(
        hybrid_results, f"Hybrid Search    |  query: '{query}'"
    )

    # --- Example 2: multi-query (multiple phrasings of the same intent) ---
    queries = [
        "vector similarity search",
        "embedding based retrieval",
        "dense vector database",
    ]
    multi_results = index.multi_query_search(queries, top_k=3)
    index.format_results(
        multi_results,
        f"Multi-Query Hybrid Search  |  queries: {queries}",
    )

    # --- Example 3: semantic-heavy vs vector-heavy weighting ---
    for sem_w, vec_w, label in [
        (0.8, 0.2, "Semantic-heavy (80% semantic, 20% vector)"),
        (0.2, 0.8, "Vector-heavy   (20% semantic, 80% vector)"),
        (0.5, 0.5, "Balanced       (50% semantic, 50% vector)"),
    ]:
        results = index.hybrid_search(
            "machine learning data",
            top_k=3,
            semantic_weight=sem_w,
            vector_weight=vec_w,
        )
        index.format_results(results, label)


if __name__ == "__main__":
    run_demo()
