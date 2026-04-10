"""vectorstore — ChromaDB ingestion and reranked retrieval.

Public API
----------
VectorStore : manages a persistent ChromaDB collection with
              cross-encoder reranking.
"""

from modules.vectorstore.store import VectorStore

__all__ = ["VectorStore"]
