"""LangGraph node functions for the RAG pipeline.

Each function follows the LangGraph node contract:
  - Accepts the full ``RAGState`` dict.
  - Returns a *partial* state dict with only the keys it updates.

Nodes
-----
node_retrieve : fetch top-k chunks from the VectorStore.
node_grade    : filter irrelevant chunks with a Groq LLM call.
node_generate : synthesise a final answer from graded context.
"""

import json

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from modules.logger import get_logger
from modules.rag.prompts import GENERAL_PROMPT, GENERATE_PROMPT, GRADE_PROMPT
from modules.rag.state import RAGState
from modules.vectorstore import VectorStore

logger = get_logger(__name__)


def build_nodes(store: VectorStore, llm: ChatGroq) -> dict:
    """Build and return the RAG node functions.

    Closures capture *store* and *llm* so the returned callables match
    the ``(state) → partial_state`` signature LangGraph expects.

    Args:
        store: Pre-populated vector store for retrieval.
        llm: Groq chat model for grading and generation.

    Returns:
        dict: Keys ``"classify"``, ``"retrieve"``, ``"grade"``,
            ``"generate"`` mapping to the corresponding node callables.
    """
    grader_chain = GRADE_PROMPT | llm | StrOutputParser()
    generate_chain = GENERATE_PROMPT | llm | StrOutputParser()
    general_chain = GENERAL_PROMPT | llm | StrOutputParser()

    # ------------------------------------------------------------------
    # Node: classify
    # ------------------------------------------------------------------

    def node_classify(state: RAGState) -> dict:
        """Classify whether the question needs document retrieval.

        General questions (greetings, chitchat, general knowledge) skip
        retrieval. Specific/domain questions require retrieval.

        Args:
            state: Current graph state.

        Returns:
            dict: ``{"needs_retrieval": bool}``
        """
        question = state["question"]
        logger.info(f"[classify] analyzing question='{question}'")

        # Simple heuristics to detect general questions
        general_markers = [
            "hi",
            "hello",
            "hey",
            "how are you",
            "what's up",
            "thanks",
            "thank you",
            "help",
            "who are you",
            "what is this",
        ]

        question_lower = question.lower().strip()

        # Check if question is a general greeting or simple query
        is_general = any(
            question_lower.startswith(marker) or question_lower == marker
            for marker in general_markers
        )

        needs_retrieval = not is_general
        status = "NEEDS RETRIEVAL" if needs_retrieval else "GENERAL"
        logger.debug(f"[classify] {status}")

        return {"needs_retrieval": needs_retrieval}

    # ------------------------------------------------------------------
    # Node: retrieve
    # ------------------------------------------------------------------

    def node_retrieve(state: RAGState) -> dict:
        """Fetch top-k relevant chunks from the vector store.

        Args:
            state: Current graph state.

        Returns:
            dict: ``{"documents": [...]}``
        """
        question = state["question"]
        logger.info(f"[retrieve] query='{question}'")

        try:
            docs = store.retrieve(question)
        except Exception as exc:
            logger.exception(f"[retrieve] VectorStore.retrieve failed: {exc}")
            docs = []

        logger.debug(f"[retrieve] {len(docs)} chunk(s) returned")
        return {"documents": docs}

    # ------------------------------------------------------------------
    # Node: grade
    # ------------------------------------------------------------------

    def node_grade(state: RAGState) -> dict:
        """Filter retrieved documents for relevance using the Groq LLM.

        One LLM call is made per document.  Documents whose JSON verdict
        cannot be parsed are kept (fail-open strategy).

        Args:
            state: Current graph state.

        Returns:
            dict: ``{"documents": [...]}`` containing only relevant docs.
        """
        question = state["question"]
        documents = state["documents"]
        logger.info(f"[grade] grading {len(documents)} doc(s) for relevance")

        relevant: list[Document] = []
        for idx, doc in enumerate(documents):
            try:
                raw = grader_chain.invoke(
                    {
                        "question": question,
                        "document": doc.page_content[:1500],
                    }
                )
                cleaned = (
                    raw.strip()
                    .removeprefix("```json")
                    .removeprefix("```")
                    .removesuffix("```")
                    .strip()
                )
                verdict = json.loads(cleaned)
                is_relevant = bool(verdict.get("relevant", False))
            except Exception as exc:
                logger.warning(
                    f"[grade] doc #{idx + 1} parse error ({exc}) — "
                    "defaulting to relevant=True"
                )
                is_relevant = True  # noqa: F841

            status = "RELEVANT" if is_relevant else "IRRELEVANT — dropped"
            logger.debug(f"[grade] doc #{idx + 1} → {status}")

            if is_relevant:
                relevant.append(doc)

        logger.info(f"[grade] {len(relevant)}/{len(documents)} docs kept")
        # Overwrite documents with only the relevant subset
        return {"documents": relevant}

    # ------------------------------------------------------------------
    # Node: generate
    # ------------------------------------------------------------------

    def node_generate(state: RAGState) -> dict:
        """Synthesise a final answer based on question classification.

        For general questions (greetings, chitchat): respond directly using
        LLM. For domain questions: use retrieved documents if available,
        otherwise fallback.

        Args:
            state: Current graph state with graded documents.

        Returns:
            dict: ``{"answer": str, "messages": [AIMessage]}``
        """
        question = state["question"]
        documents = state["documents"]
        needs_retrieval = state.get("needs_retrieval", True)

        logger.info(
            f"[generate] needs_retrieval={needs_retrieval}, "
            f"docs={len(documents)}"
        )

        # CASE 1: General question — answer directly without documents
        if not needs_retrieval:
            logger.info("[generate] general question → direct LLM response")
            try:
                answer = general_chain.invoke({"question": question})
                logger.success(
                    f"[generate] general answer produced — "
                    f"~{len(answer.split())} words"
                )
            except Exception as exc:
                logger.exception(f"[generate] general LLM call failed: {exc}")
                answer = f"Error generating response: {exc}"

        # CASE 2: Domain question with documents — answer with context
        elif documents:
            logger.info("[generate] domain question with context")
            context = "\n\n---\n\n".join(doc.page_content for doc in documents)
            try:
                answer = generate_chain.invoke(
                    {"context": context, "question": question}
                )
                logger.success(
                    f"[generate] answer produced — "
                    f"~{len(answer.split())} words"
                )
            except Exception as exc:
                logger.exception(f"[generate] LLM call failed: {exc}")
                answer = f"Generation failed: {exc}"

        # CASE 3: Domain question but no relevant documents found
        else:
            logger.warning("[generate] domain question but no documents")
            answer = (
                "I could not find relevant information in the indexed "
                "documents to answer your question."
            )

        return {
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    return {
        "classify": node_classify,
        "retrieve": node_retrieve,
        "grade": node_grade,
        "generate": node_generate,
    }
