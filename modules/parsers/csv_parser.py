"""CSV parser using pandas.

Groups rows into fixed-size batches, serialises each batch back to CSV
text, then chunks with ``RecursiveCharacterTextSplitter``.
"""

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from modules.logger import get_logger
from modules.parsers.base import BaseParser

logger = get_logger(__name__)

_ROWS_PER_BATCH: int = 50


class CSVParser(BaseParser):
    """Parse a CSV file into chunked LangChain Document objects.

    Rows are batched in groups of ``_ROWS_PER_BATCH`` to preserve
    tabular context before further chunking.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initialise the CSV parser.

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
            f"CSVParser ready — chunk_size={chunk_size}, " f"chunk_overlap={chunk_overlap}",
        )

    def parse(self, file_path: str) -> list[Document]:
        """Parse *file_path* and return chunked Document objects.

        Args:
        ----
            file_path (str): Path to the CSV file.

        Returns:
        -------
            List[Document]: Chunked documents with ``source``, ``type``,
                ``row_start``, and ``row_end`` metadata.

        Raises:
        ------
            Exception: Re-raises any exception from pandas.

        """
        logger.info(f"CSVParser.parse — '{file_path}'")

        try:
            df = pd.read_csv(file_path, encoding="utf-8", on_bad_lines="skip")
            logger.debug(
                f"CSV loaded — {len(df)} rows × {len(df.columns)} columns",
            )
        except Exception as exc:
            logger.exception(f"pandas failed to read '{file_path}': {exc}")
            raise

        documents: list[Document] = []
        for start in range(0, len(df), _ROWS_PER_BATCH):
            end = min(start + _ROWS_PER_BATCH, len(df))
            batch = df.iloc[start:end]
            documents.append(
                Document(
                    page_content=batch.to_csv(index=False),
                    metadata={
                        "source": file_path,
                        "type": "csv",
                        "row_start": start,
                        "row_end": end,
                    },
                ),
            )

        logger.debug(
            f"CSV batched into {len(documents)} document(s) " f"({_ROWS_PER_BATCH} rows each)",
        )

        chunks = self._splitter.split_documents(documents)
        logger.success(
            f"CSVParser done — '{file_path}' → {len(chunks)} chunks",
        )
        return chunks
