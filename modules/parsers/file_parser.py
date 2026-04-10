"""FileParser — unified facade over all concrete parsers.

Selects the correct parser (PDF / HTML / CSV) from the file extension
and delegates to it.  All callers interact with this single class.
"""

from langchain_core.documents import Document

from modules.logger import get_logger
from modules.parsers.csv_parser import CSVParser
from modules.parsers.html_parser import HTMLParser
from modules.parsers.pdf_parser import PDFParser

logger = get_logger(__name__)

# Map file extension → concrete parser class
_PARSER_MAP = {
    "pdf": PDFParser,
    "html": HTMLParser,
    "htm": HTMLParser,
    "csv": CSVParser,
}


class FileParser:
    """Unified file parser that dispatches by extension.

    Instantiates the appropriate concrete parser on demand and exposes
    a single ``parse`` method plus convenience wrappers for each type.

    Attributes
    ----------
        chunk_size (int): Passed to every concrete parser.
        chunk_overlap (int): Passed to every concrete parser.

    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initialise the facade.

        Args:
        ----
            chunk_size (int): Maximum characters per chunk.
            chunk_overlap (int): Overlap between consecutive chunks.

        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.debug(
            f"FileParser facade ready — chunk_size={chunk_size}, " f"chunk_overlap={chunk_overlap}",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, file_path: str) -> list[Document]:
        """Auto-detect the file type and parse *file_path*.

        Args:
        ----
            file_path (str): Path to a supported file (pdf/html/htm/csv).

        Returns:
        -------
            List[Document]: Chunked documents.

        Raises:
        ------
            ValueError: If the file extension is not supported.

        """
        ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
        parser_cls = _PARSER_MAP.get(ext)

        if parser_cls is None:
            raise ValueError(
                f"Unsupported file extension '{ext}'. " f"Supported: {list(_PARSER_MAP.keys())}",
            )

        logger.info(
            f"FileParser.parse — routing '{file_path}' to " f"{parser_cls.__name__}",
        )
        parser = parser_cls(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        return parser.parse(file_path)

    # Convenience wrappers retained for backward compatibility

    def parse_pdf(self, file_path: str) -> list[Document]:
        """Parse a PDF file.

        Args:
        ----
            file_path (str): Path to the PDF.

        Returns:
        -------
            List[Document]: Chunked documents.

        """
        return PDFParser(self.chunk_size, self.chunk_overlap).parse(file_path)

    def parse_html(self, file_path: str) -> list[Document]:
        """Parse an HTML file.

        Args:
        ----
            file_path (str): Path to the HTML file.

        Returns:
        -------
            List[Document]: Chunked documents.

        """
        return HTMLParser(self.chunk_size, self.chunk_overlap).parse(file_path)

    def parse_csv(self, file_path: str) -> list[Document]:
        """Parse a CSV file.

        Args:
        ----
            file_path (str): Path to the CSV file.

        Returns:
        -------
            List[Document]: Chunked documents.

        """
        return CSVParser(self.chunk_size, self.chunk_overlap).parse(file_path)
