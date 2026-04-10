"""RAG graph state definition.

Kept in its own module so nodes, the graph builder, and external callers
can all import ``RAGState`` without circular dependencies.
"""

from collections.abc import Sequence
from typing import Annotated

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


def _append(a: list, b: list) -> list:
    """Reducer that appends *b* to *a* (used by Annotated fields)."""
    return a + b


class RAGState(TypedDict):
    """Typed state carried through every node of the RAG graph.

    Attributes:
        question: The user's natural-language question.
        documents: Chunks accumulated across retrieve and grade nodes.
        messages: Conversation history (HumanMessage / AIMessage pairs).
        answer: Final generated answer string.
        needs_retrieval: Whether the question requires document retrieval.
    """

    question: str
    documents: Annotated[list[Document], _append]
    messages: Annotated[Sequence[BaseMessage], _append]
    answer: str
    needs_retrieval: bool
