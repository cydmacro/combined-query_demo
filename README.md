# combined-query_demo

多语义和向量查询示例 — A Python demo that shows how to combine **semantic (TF-IDF keyword) search** and **vector (embedding-based) search** into a unified hybrid retrieval system.

## Overview

Modern search systems often blend two complementary signals:

| Signal | Description |
|--------|-------------|
| **Semantic / keyword search** | TF-IDF scores how well document tokens match the query |
| **Vector search** | Cosine similarity between dense embeddings captures meaning |
| **Hybrid search** | Merges both rankings via Reciprocal Rank Fusion (RRF) |
| **Multi-query search** | Runs several phrasings of the same intent and merges the results |

## Requirements

- Python 3.8+
- numpy
- scikit-learn

```bash
pip install -r requirements.txt
```

## Usage

```bash
python combined_query_demo.py
```

The script runs three demo scenarios:

1. **Single-query, three modes** – semantic, vector, and hybrid search on `"vector similarity search"`.
2. **Multi-query hybrid search** – merges results for three phrasings of the same topic.
3. **Weight comparison** – shows how shifting the semantic/vector weight changes rankings.

## Running Tests

```bash
python -m pytest test_combined_query_demo.py -v
```

## Key Classes & Functions

| Symbol | Description |
|--------|-------------|
| `CombinedQueryIndex` | Builds TF-IDF and dense-vector indexes over a document list |
| `.semantic_search(query, top_k)` | TF-IDF cosine similarity ranking |
| `.vector_search(query, top_k)` | Embedding cosine similarity ranking |
| `.hybrid_search(query, top_k, …)` | Weighted RRF combination of both |
| `.multi_query_search(queries, top_k, …)` | Aggregates hybrid scores across multiple queries |
| `_simple_embedding(text, dim)` | Deterministic pseudo-embedding (replace with a real model in production) |

> **Note:** The built-in `_simple_embedding` function is a lightweight stand-in for demonstration purposes.  
> In production, replace it with a real sentence-embedding model such as  
> [`sentence-transformers`](https://www.sbert.net/) or an API like OpenAI Embeddings.
