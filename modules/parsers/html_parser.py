"""HTML parser using LangChain's UnstructuredHTMLLoader.

Loads an HTML file, normalises whitespace, then chunks the content
with ``RecursiveCharacterTextSplitter``.
"""

from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from modules.logger import get_logger
from modules.parsers.base import BaseParser

logger = get_logger(__name__)


class HTMLParser(BaseParser):
    """Parse an HTML file into chunked LangChain Document objects.

    Delegates raw loading to ``UnstructuredHTMLLoader`` and applies a
    ``RecursiveCharacterTextSplitter`` for downstream RAG compatibility.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initialise the HTML parser.

        Args:
        ----
            chunk_size (int): Maximum characters per chunk.
            chunk_overlap (int): Overlap between consecutive chunks.

        """
        super().__init__(chunk_size, chunk_overlap)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        logger.debug(
            f"HTMLParser ready — chunk_size={chunk_size}, " f"chunk_overlap={chunk_overlap}",
        )

    def parse(self, file_path: str) -> list[Document]:
        """Parse *file_path* and return chunked Document objects.

        Args:
        ----
            file_path (str): Path to the HTML file.

        Returns:
        -------
            List[Document]: Chunked documents with ``source`` and
                ``type`` metadata.

        Raises:
        ------
            Exception: Re-raises any exception from UnstructuredHTMLLoader.

        """
        logger.info(f"HTMLParser.parse — '{file_path}'")

        try:
            loader = UnstructuredHTMLLoader(file_path)
            raw_docs = loader.load()
            logger.debug(
                f"UnstructuredHTMLLoader loaded {len(raw_docs)} section(s)",
            )
        except Exception as exc:
            logger.exception(
                f"UnstructuredHTMLLoader failed for '{file_path}': {exc}",
            )
            raise

        documents: list[Document] = []
        for idx, doc in enumerate(raw_docs):
            text = doc.page_content.strip().replace("\n\n\n", "\n\n")
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "type": "html",
                        **doc.metadata,
                    },
                ),
            )
            logger.debug(
                f"Section {idx + 1}/{len(raw_docs)} — {len(text)} chars",
            )

        chunks = self._splitter.split_documents(documents)
        logger.success(
            f"HTMLParser done — '{file_path}' → {len(chunks)} chunks",
        )
        return chunks
