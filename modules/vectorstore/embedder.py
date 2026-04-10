"""Embedding function wrapper for ChromaDB.

Wraps ``SentenceTransformerEmbeddingFunction`` so the rest of the
codebase never imports from ``chromadb.utils`` directly.
"""

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)

from modules.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_MODEL = "all-MiniLM-L6-v2"


def build_embedding_function(
    model_name: str = _DEFAULT_MODEL,
) -> SentenceTransformerEmbeddingFunction:
    """Create a ChromaDB-compatible sentence-transformer embedding function.

    Args:
    ----
        model_name (str): HuggingFace model identifier.

    Returns:
    -------
        SentenceTransformerEmbeddingFunction: Ready-to-use embedding fn.

    """
    logger.debug(f"Loading embedding model: '{model_name}'")
    fn = SentenceTransformerEmbeddingFunction(model_name=model_name)
    logger.debug(f"Embedding function ready — model='{model_name}'")
    return fn
