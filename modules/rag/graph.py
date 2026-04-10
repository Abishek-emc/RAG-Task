"""RAGGraph — LangGraph StateGraph wiring for the RAG pipeline.

Compiles a multi-node graph with decision routing:

    START → classify → [needs_retrieval?]
                        ├─ Yes → retrieve → grade → generate → END
                        └─ No  → generate → END

The graph is stateful via ``RAGState`` and uses Groq as the LLM backend
for both document grading and answer generation.
"""

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from config import LLM_MODEL
from modules.logger import get_logger
from modules.rag.nodes import build_nodes
from modules.rag.state import RAGState
from modules.vectorstore import VectorStore

logger = get_logger(__name__)

_DEFAULT_MODEL = LLM_MODEL


class RAGGraph:
    """Compiled LangGraph RAG pipeline backed by VectorStore & Groq LLM.

    Attributes:
        model_name: Groq model identifier in use.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        groq_api_key: str,
        model: str = _DEFAULT_MODEL,
    ) -> None:
        """Initialise and compile the RAG graph.

        Args:
            vector_store: Pre-populated vector store instance.
            groq_api_key: Groq API key for LLM calls.
            model: Groq model name to use for grading and generation.

        """
        self.model_name = model

        logger.info(f"RAGGraph init — model='{model}'")

        self._llm = ChatGroq(
            api_key=groq_api_key,
            model=model,
            temperature=0.0,
        )

        nodes = build_nodes(store=vector_store, llm=self._llm)
        self._graph = self._compile(nodes)

        logger.success("RAGGraph compiled and ready")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, question: str) -> dict:
        """Execute the full RAG pipeline for *question*.

        Args:
            question: User's natural-language question.

        Returns:
            dict: Final graph state with keys ``answer``, ``documents``,
                and ``messages``.
        """
        logger.info(f"RAGGraph.run — question='{question}'")

        initial: RAGState = {
            "question": question,
            "documents": [],
            "messages": [HumanMessage(content=question)],
            "answer": "",
            "needs_retrieval": False,
        }

        final = self._graph.invoke(initial)

        logger.success(
            f"RAGGraph.run complete — "
            f"docs_used={len(final.get('documents', []))}"
        )
        return final

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _compile(self, nodes: dict):
        """Build and compile the StateGraph from *nodes*.

        Adds conditional routing: if needs_retrieval is True, flow to
        retrieve→grade→generate. Otherwise, skip to generate directly.

        Args:
            nodes: Mapping of node name → callable returned by
                ``build_nodes``.

        Returns:
            Compiled LangGraph graph ready to invoke.
        """
        logger.debug("Building RAG StateGraph")

        graph = StateGraph(RAGState)

        # Add all nodes
        graph.add_node("classify", nodes["classify"])
        graph.add_node("retrieve", nodes["retrieve"])
        graph.add_node("grade", nodes["grade"])
        graph.add_node("generate", nodes["generate"])

        # START → classify
        graph.add_edge(START, "classify")

        # Conditional edge: classify → (retrieve or generate)
        def route_after_classify(state: RAGState) -> str:
            """Route based on whether retrieval is needed."""
            return "retrieve" if state["needs_retrieval"] else "generate"

        graph.add_conditional_edges(
            "classify",
            route_after_classify,
            {
                "retrieve": "retrieve",
                "generate": "generate",
            },
        )

        # retrieve → grade → generate (normal RAG flow)
        graph.add_edge("retrieve", "grade")
        graph.add_edge("grade", "generate")

        # generate → END
        graph.add_edge("generate", END)

        compiled = graph.compile()
        logger.debug("StateGraph compiled successfully")
        return compiled
