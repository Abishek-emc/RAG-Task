"""Abstract base class for all file parsers.

Every concrete parser must implement ``parse``, which accepts a file-system
path and returns a list of chunked LangChain ``Document`` objects.
"""

from abc import ABC, abstractmethod

from langchain_core.documents import Document


class BaseParser(ABC):
    """Minimal contract that every parser must satisfy.

    Attributes
    ----------
        chunk_size (int): Maximum character length of each output chunk.
        chunk_overlap (int): Character overlap between consecutive chunks.

    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initialise base chunking parameters.

        Args:
        ----
            chunk_size (int): Maximum characters per chunk.
            chunk_overlap (int): Overlap between consecutive chunks.

        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def parse(self, file_path: str) -> list[Document]:
        """Parse *file_path* and return chunked Document objects.

        Args:
        ----
            file_path (str): Absolute or relative path to the input file.

        Returns:
        -------
            List[Document]: Chunked documents ready for vector ingestion.

        """
