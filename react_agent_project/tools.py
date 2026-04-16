from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document
from langchain_core.tools.retriever import create_retriever_tool

# Sample documents for retriever
docs = [
    Document(page_content="LangChain is a framework for developing applications powered by language models."),
    Document(page_content="Groq provides fast inference for large language models."),
    Document(page_content="ReAct is a prompting technique that combines reasoning and acting."),
    Document(page_content="Opik is used for LLM observability and evaluation."),
]

# Create vector store
embeddings = FakeEmbeddings(size=128)  # Simple embeddings for demo
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# Tools
web_search = DuckDuckGoSearchRun()

retriever_tool = create_retriever_tool(
    retriever,
    "knowledge_base",
    "Search and return information from the knowledge base."
)