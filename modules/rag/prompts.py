"""Prompt templates for the RAG pipeline nodes.

Keeping prompts in a dedicated module makes them easy to iterate on
without touching node logic or graph wiring.
"""

from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Grading prompt
# ---------------------------------------------------------------------------

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a relevance grader. "
                "Given a document and a question, respond with ONLY a JSON "
                'object: {"relevant": true} or {"relevant": false}. '
                "No preamble, no explanation, no markdown fences."
            ),
        ),
        (
            "human",
            "Question: {question}\n\nDocument:\n{document}",
        ),
    ],
)

# ---------------------------------------------------------------------------
# Generation prompt
# ---------------------------------------------------------------------------

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful assistant that answers questions strictly "
                "based on the provided context. "
                "If the context does not contain enough information, say so "
                "clearly. Be concise and accurate."
            ),
        ),
        (
            "human",
            ("Context:\n{context}\n\n" "Question: {question}\n\n" "Answer:"),
        ),
    ],
)

# ---------------------------------------------------------------------------
# General question prompt (for non-retrieval questions like greetings)
# ---------------------------------------------------------------------------

GENERAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a friendly and helpful assistant. "
                "Answer the user's question directly and concisely. "
                "Be warm and professional."
            ),
        ),
        (
            "human",
            "{question}",
        ),
    ],
)
