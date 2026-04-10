"""VectorStore — ChromaDB-backed document store with reranking.

Handles batch ingestion and two-stage retrieval:
  1. Approximate nearest-neighbour search via ChromaDB embeddings.
  2. Precise cross-encoder reranking via ``Reranker``.
"""

import chromadb
from langchain_core.documents import Document

from modules.logger import get_logger
from modules.vectorstore.embedder import build_embedding_function
from modules.vectorstore.reranker import Reranker

logger = get_logger(__name__)

_CHROMA_MAX_BATCH: int = 5000


class VectorStore:
    """Persistent ChromaDB vector store with cross-encoder reranking.

    Attributes
    ----------
        top_k (int): Candidates fetched from ChromaDB before reranking.
        rerank_top_n (int): Final results returned after reranking.

    """

    def __init__(
        self,
        collection_name: str = "rag_collection",
        embedding_model: str = "all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 10,
        rerank_top_n: int = 3,
        persist_directory: str = "./chroma_db",
    ) -> None:
        """Initialise the vector store.

        Args:
        ----
            collection_name (str): Name of the ChromaDB collection.
            embedding_model (str): Sentence-transformer model for embeddings.
            reranker_model (str): Cross-encoder model for reranking.
            top_k (int): Candidates retrieved before reranking.
            rerank_top_n (int): Final results after reranking.
            persist_directory (str): Directory for ChromaDB persistence.

        """
        self.top_k = top_k
        self.rerank_top_n = rerank_top_n

        logger.info(
            f"VectorStore init — collection='{collection_name}', "
            f"top_k={top_k}, rerank_top_n={rerank_top_n}",
        )

        self._client = chromadb.PersistentClient(path=persist_directory)
        self._embedding_fn = build_embedding_function(embedding_model)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
        )
        self._reranker = Reranker(reranker_model)

        logger.success(
            f"VectorStore ready — " f"{self._collection.count()} existing chunks in collection",
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, documents: list[Document]) -> None:
        """Embed and store LangChain Document objects into ChromaDB.

        Splits input into safe batches to stay under ChromaDB's internal
        limit of 5 461 items per call.
        Args:
        ----
            documents (List[Document]): Chunked documents to ingest.

        """
        if not documents:
            logger.warning("VectorStore.ingest — no documents provided, skipping")
            return

        total = len(documents)
        logger.info(
            f"VectorStore.ingest — {total} chunks " f"in batches of {_CHROMA_MAX_BATCH}",
        )

        batches = [documents[i : i + _CHROMA_MAX_BATCH] for i in range(0, total, _CHROMA_MAX_BATCH)]

        for batch_num, batch in enumerate(batches, 1):
            base_idx = self._collection.count()
            ids = [f"doc_{base_idx + i}" for i in range(len(batch))]
            texts = [doc.page_content for doc in batch]
            metas = [{
                k: str(v) for k, v in doc.metadata.items()
                } for doc in batch]

            self._collection.add(ids=ids, documents=texts, metadatas=metas)

            logger.success(
                f"Batch {batch_num}/{len(batches)} ingested — "
                f"{len(batch)} chunks | "
                f"collection total: {self._collection.count()}",
            )

        logger.success(
            f"VectorStore.ingest complete — {total} chunks added",
        )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> list[Document]:
        """Retrieve and rerank the most relevant documents for *query*.

        Steps:
            1. Cosine similarity search in ChromaDB (top_k candidates).
            2. Cross-encoder reranking (top rerank_top_n results).

        Args:
        ----
            query (str): The search query string.

        Returns:
        -------
            List[Document]: Reranked top-n documents with ``rerank_score``
                injected into metadata.

        """
        if self._collection.count() == 0:
            logger.warning("VectorStore.retrieve — collection is empty")
            return []

        logger.info(f"VectorStore.retrieve — query='{query}'")

        n_results = min(self.top_k, self._collection.count())
        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
        )

        candidate_texts: list[str] = results["documents"][0]
        candidate_metas: list[dict] = results["metadatas"][0]

        logger.debug(
            f"ChromaDB returned {len(candidate_texts)} candidates",
        )

        ranked = self._reranker.rank(
            query,
            candidate_texts,
            self.rerank_top_n,
        )

        # Rebuild Document objects with rerank_score in metadata
        meta_by_text = {t: m for t, m in zip(
            candidate_texts, candidate_metas, strict=False)}
        docs: list[Document] = []
        for score, text in ranked:
            meta = {**meta_by_text.get(text, {}), "rerank_score": str(score)}
            docs.append(Document(page_content=text, metadata=meta))

        logger.success(
            f"VectorStore.retrieve — returning {len(docs)} reranked results",
        )
        return docs

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def collection_info(self) -> dict:
        """Return basic stats about the current ChromaDB collection.

        Returns
        -------
            dict: Keys ``collection_name`` and ``document_count``.

        """
        return {
            "collection_name": self._collection.name,
            "document_count": self._collection.count(),
        }
