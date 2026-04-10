"""Cross-encoder reranker wrapper.

Isolates ``sentence_transformers.CrossEncoder`` so the VectorStore
class stays focused on storage concerns.
"""

from sentence_transformers import CrossEncoder

from modules.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Score (query, passage) pairs with a cross-encoder model.

    Attributes
    ----------
        model_name (str): HuggingFace model identifier used for scoring.

    """

    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        """Initialise the cross-encoder.

        Args:
        ----
            model_name (str): HuggingFace model identifier.

        """
        self.model_name = model_name
        logger.debug(f"Loading reranker model: '{model_name}'")
        self._encoder = CrossEncoder(model_name)
        logger.debug(f"Reranker ready — model='{model_name}'")

    def rank(
        self,
        query: str,
        texts: list[str],
        top_n: int,
    ) -> list[tuple[float, str]]:
        """Score *texts* against *query* and return the top-n by score.

        Args:
        ----
            query (str): The search query.
            texts (List[str]): Candidate passages to score.
            top_n (int): Number of results to return.

        Returns:
        -------
            List[Tuple[float, str]]: ``(score, text)`` pairs sorted by
                score descending, truncated to *top_n*.

        """
        if not texts:
            return []

        pairs: list[tuple[str, str]] = [(query, t) for t in texts]
        scores: list[float] = self._encoder.predict(pairs)

        ranked = sorted(
            zip(scores, texts, strict=False),
            key=lambda x: x[0],
            reverse=True,
        )

        logger.debug(
            f"Reranker scored {len(texts)} candidates, " f"returning top {top_n}",
        )
        return list(ranked[:top_n])
