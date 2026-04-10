"""PDF parser using the Marker library.

Converts a PDF to Markdown with ``PdfConverter`` then chunks the text
with LangChain's ``RecursiveCharacterTextSplitter``.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered

from modules.logger import get_logger
from modules.parsers.base import BaseParser

logger = get_logger(__name__)


class PDFParser(BaseParser):
    """Parse a PDF file into chunked LangChain Document objects.

    Uses the Marker library for high-quality PDF → Markdown conversion,
    then splits the result with ``RecursiveCharacterTextSplitter``.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initialise the PDF parser.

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
            f"PDFParser ready — chunk_size={chunk_size}, " f"chunk_overlap={chunk_overlap}",
        )

    def parse(self, file_path: str) -> list[Document]:
        """Parse *file_path* and return chunked Document objects.

        Args:
        ----
            file_path (str): Path to the input PDF file.

        Returns:
        -------
            List[Document]: Chunked documents with ``source`` and
                ``type`` metadata.

        Raises:
        ------
            Exception: Re-raises any exception from Marker or the splitter.

        """
        logger.info(f"PDFParser.parse — '{file_path}'")

        try:
            logger.debug("Initialising PdfConverter and loading models...")
            converter = PdfConverter(artifact_dict=create_model_dict())
            rendered = converter(file_path)
            text, _, _ = text_from_rendered(rendered)
            markdown = text.strip()
            logger.debug(
                f"PDF conversion complete — {len(markdown)} chars extracted",
            )
        except Exception as exc:
            logger.exception(f"Marker conversion failed for '{file_path}': {exc}")
            raise

        raw_doc = Document(
            page_content=markdown,
            metadata={"source": file_path, "type": "pdf"},
        )

        chunks = self._splitter.split_documents([raw_doc])
        logger.success(
            f"PDFParser done — '{file_path}' → {len(chunks)} chunks",
        )
        return chunks
