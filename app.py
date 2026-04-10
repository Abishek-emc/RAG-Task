"""
Streamlit RAG interface — upload, index, and ask questions via Groq.

Flow
----
01 Upload  : PDF / HTML / CSV → FileParser → VectorStore (ChromaDB)
02 Ask     : question → RAGGraph (retrieve → grade → generate via Groq)
03 Results : LLM answer + supporting source chunks
"""

import os
import shutil
import tempfile

import streamlit as st

from config import (
    GROQ_API_KEY,
    PERSIST_DIR,
    SUPPORTED_EXTENSIONS,
    LLM_MODEL,
)
from modules.logger import get_logger
from modules.parsers import FileParser
from modules.rag import RAGGraph
from modules.vectorstore import VectorStore

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url(
    'https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800
    &family=DM+Mono:ital,wght@0,300;0,400;1,300&display=swap'
    );

    html, body, [class*="css"] { font-family: 'DM Mono', monospace; }
    .stApp { background-color: #0a0a0f; color: #e8e6f0; }

    .rag-header {
        font-family: 'Syne', sans-serif; font-weight: 800;
        font-size: 2.8rem; letter-spacing: -0.03em;
        background: linear-gradient(135deg, #c8b8ff 0%, #7ee8fa 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; margin-bottom: 0.2rem;
    }
    .rag-subtitle {
        font-family: 'DM Mono', monospace; font-size: 0.78rem;
        color: #6b6880; letter-spacing: 0.12em;
        text-transform: uppercase; margin-bottom: 2.5rem;
    }
    [data-testid="stFileUploader"] {
        background: #13121a; border: 1.5px dashed #2e2b40;
        border-radius: 12px; padding: 1rem; transition: border-color 0.2s;
    }
    [data-testid="stFileUploader"]:hover { border-color: #7c6fcd; }
    .file-badge {
        display: inline-flex; align-items: center; gap: 8px;
        background: #1a1826; border: 1px solid #2e2b40;
        border-radius: 8px; padding: 10px 16px; font-size: 0.82rem;
        color: #c8b8ff; margin-bottom: 1rem;
        font-family: 'DM Mono', monospace; width: 100%;
        box-sizing: border-box;
    }
    .file-type-pill {
        background: #2a1f5e; color: #b8a8ff; border-radius: 4px;
        padding: 2px 8px; font-size: 0.72rem; font-weight: 600;
        letter-spacing: 0.08em; text-transform: uppercase;
    }
    .metric-card {
        background: #13121a; border: 1px solid #1e1c2e;
        border-radius: 10px; padding: 16px 20px; text-align: center;
    }
    .metric-value {
        font-family: 'Syne', sans-serif; font-size: 2rem;
        font-weight: 700; color: #c8b8ff;
    }
    .metric-label {
        font-size: 0.7rem; color: #5a5870; text-transform: uppercase;
        letter-spacing: 0.1em; margin-top: 4px;
    }
    .answer-box {
        background: #0d1320; border: 1px solid #1e3a5f;
        border-left: 3px solid #7ee8fa; border-radius: 10px;
        padding: 20px 24px; margin-bottom: 24px; font-size: 0.9rem;
        line-height: 1.75; color: #dff0ff;
        white-space: pre-wrap; word-break: break-word;
    }
    .result-card {
        background: #13121a; border: 1px solid #1e1c2e;
        border-left: 3px solid #7c6fcd; border-radius: 10px;
        padding: 20px 24px; margin-bottom: 16px; position: relative;
    }
    .result-rank {
        font-family: 'Syne', sans-serif; font-size: 0.7rem;
        font-weight: 700; color: #5a5870; letter-spacing: 0.15em;
        text-transform: uppercase; margin-bottom: 8px;
    }
    .result-score {
        position: absolute; top: 20px; right: 20px;
        background: #1f1a3a; color: #9d8eff; font-size: 0.72rem;
        padding: 3px 10px; border-radius: 20px;
        font-family: 'DM Mono', monospace;
    }
    .result-content {
        font-size: 0.85rem; line-height: 1.7; color: #c4c0d8;
        white-space: pre-wrap; word-break: break-word;
    }
    .result-meta {
        margin-top: 12px; font-size: 0.7rem; color: #3e3c52;
        display: flex; gap: 16px;
    }
    .result-meta span { color: #5a5870; }
    .stTextArea > div > div > textarea {
        background: #13121a !important; border: 1.5px solid #2e2b40 !important;
        border-radius: 10px !important; color: #e8e6f0 !important;
        font-family: 'DM Mono', monospace !important;
        font-size: 0.9rem !important; padding: 14px 18px !important;
        resize: none !important; min-height: 110px !important;
    }
    .stTextArea > div > div > textarea:focus {
        border-color: #7c6fcd !important;
        box-shadow: 0 0 0 3px rgba(124, 111, 205, 0.12) !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #5a4fcf, #7c6fcd) !important;
        color: white !important; border: none !important;
        border-radius: 8px !important;
        font-family: 'Syne', sans-serif !important; font-weight: 600 !important;
        letter-spacing: 0.05em !important; padding: 10px 28px !important;
        transition: opacity 0.2s !important; width: 100% !important;
    }
    .stButton > button:hover { opacity: 0.88 !important; }
    [data-testid="stSidebar"] {
        background: #0e0d15 !important;
        border-right: 1px solid #1a1826 !important;
    }
    [data-testid="stSidebar"] .stMarkdown h3 {
        font-family: 'Syne', sans-serif; font-size: 0.85rem;
        text-transform: uppercase; letter-spacing: 0.12em; color: #5a5870;
    }
    .stSuccess {
        background: #0d1f17 !important; border: 1px solid #1a4a30 !important;
        color: #4ade80 !important; border-radius: 8px !important;
    }
    .stWarning {
        background: #1f1800 !important; border: 1px solid #3d3000 !important;
        border-radius: 8px !important;
    }
    .stSpinner > div { border-top-color: #7c6fcd !important; }
    hr { border-color: #1a1826 !important; margin: 2rem 0 !important; }
    #MainMenu, footer, header { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    """Initialise all session state keys with safe defaults."""
    defaults: dict = {
        "store": None,
        "rag_graph": None,
        "ingested_files": [],
        "total_chunks": 0,
        "last_results": [],
        "last_query": "",
        "last_answer": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    logger.debug("Session state initialised")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _detect_file_type(filename: str) -> str | None:
    """Return the lowercase extension of *filename* if supported.

    Args:
        filename (str): Uploaded filename.

    Returns:
        str | None: Extension string or ``None`` if unsupported.
    """
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    detected = ext if ext in SUPPORTED_EXTENSIONS else None
    logger.debug(f"File type detection: '{filename}' → '{detected}'")
    return detected


def _get_or_create_store(top_k: int, rerank_top_n: int) -> VectorStore:
    """Return the cached VectorStore or create a fresh one.

    Args:
        top_k (int): Candidate retrieval count before reranking.
        rerank_top_n (int): Number of final results after reranking.

    Returns:
        VectorStore: Initialised vector store.
    """
    if st.session_state.store is None:
        logger.info(
            f"Creating VectorStore — top_k={top_k}, "
            f"rerank_top_n={rerank_top_n}"
        )
        st.session_state.store = VectorStore(
            collection_name="rag_ui_collection",
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            persist_directory=PERSIST_DIR,
        )
    return st.session_state.store


def _get_or_create_rag_graph(store: VectorStore) -> RAGGraph:
    """Return the cached RAGGraph or create a fresh one.

    Args:
        store (VectorStore): Vector store backing the graph.

    Returns:
        RAGGraph: Compiled LangGraph RAG pipeline.
    """
    if st.session_state.rag_graph is None:
        logger.info("Creating RAGGraph instance")
        st.session_state.rag_graph = RAGGraph(
            vector_store=store,
            groq_api_key=GROQ_API_KEY,
            model=LLM_MODEL,
        )
    return st.session_state.rag_graph


def _parse_uploaded_file(uploaded_file, ext: str) -> list:
    """Write *uploaded_file* to a temp path, parse it, then clean up.

    Args:
        uploaded_file: Streamlit ``UploadedFile`` object.
        ext (str): Detected file extension.

    Returns:
        list: Chunked ``Document`` objects.

    Raises:
        Exception: Re-raises any parsing failure after cleanup.
    """
    parser = FileParser(chunk_size=1000, chunk_overlap=200)
    uploaded_file.seek(0)

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=f".{ext}"
    ) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    logger.info(
        f"Parsing '{uploaded_file.name}' as {ext.upper()} | "
        f"tmp={tmp_path}"
    )

    try:
        docs = parser.parse(tmp_path)
        logger.success(
            f"Parsed '{uploaded_file.name}' → {len(docs)} chunks"
        )
    except Exception as exc:
        logger.exception(
            f"Failed to parse '{uploaded_file.name}': {exc}"
        )
        raise
    finally:
        os.unlink(tmp_path)
        logger.debug(f"Temp file cleaned up: {tmp_path}")

    return docs


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _render_sidebar() -> tuple[int, int]:
    """Render the sidebar and return retrieval parameters.

    Returns:
        tuple[int, int]: ``(top_k, rerank_top_n)``
    """
    with st.sidebar:
        st.markdown(
            "<div style='font-family:Syne,sans-serif;font-weight:800;"
            "font-size:1.1rem;color:#c8b8ff;margin-bottom:0.2rem;'>"
            "⚙️ RETRIEVAL</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        st.markdown("### Candidate pool")
        top_k = st.slider(
            "top_k — vectors to retrieve",
            min_value=3,
            max_value=30,
            value=10,
            help="Candidates fetched from ChromaDB before reranking.",
        )

        st.markdown("### Final results")
        rerank_top_n = st.slider(
            "rerank_top_n — results to show",
            min_value=1,
            max_value=min(top_k, 10),
            value=3,
            help="Results returned after cross-encoder reranking.",
        )

        st.markdown("---")
        st.markdown(
            "<div style='font-family:Syne,sans-serif;font-weight:800;"
            "font-size:0.85rem;color:#7ee8fa;margin-bottom:6px;'>"
            "🤖 LLM BACKEND</div>"
            "<div style='font-size:0.72rem;color:#5a5870;'>"
            f"LangGraph · Groq · {LLM_MODEL}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        if st.session_state.store is not None:
            info = st.session_state.store.collection_info()
            st.markdown("### Collection")
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-value'>{info['document_count']}</div>"
                f"<div class='metric-label'>chunks indexed</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='font-size:0.7rem;color:#3e3c52;"
                f"margin-top:10px;'>{info['collection_name']}</div>",
                unsafe_allow_html=True,
            )

        if st.session_state.ingested_files:
            st.markdown("### Indexed files")
            for fname in st.session_state.ingested_files:
                f_ext = _detect_file_type(fname)
                icon = (
                    SUPPORTED_EXTENSIONS.get(f_ext, ("📁", ""))[0]
                    if f_ext
                    else "📁"
                )
                st.markdown(
                    f"<div style='font-size:0.75rem;color:#5a5870;"
                    f"padding:4px 0;'>{icon} {fname}</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        if st.button("🗑 Reset collection"):
            _reset_state()

    return top_k, rerank_top_n


def _reset_state() -> None:
    """Clear all session state and delete the persisted ChromaDB data."""
    logger.warning("Collection reset triggered by user")
    st.session_state.store = None
    st.session_state.rag_graph = None
    st.session_state.ingested_files = []
    st.session_state.total_chunks = 0
    st.session_state.last_results = []
    st.session_state.last_query = ""
    st.session_state.last_answer = ""
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
        logger.info(f"Deleted persist directory: {PERSIST_DIR}")
    st.rerun()


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------


def _render_upload_column(top_k: int, rerank_top_n: int) -> None:
    """Render the file upload section in the left column.

    Args:
        top_k (int): Passed to VectorStore creation.
        rerank_top_n (int): Passed to VectorStore creation.
    """
    st.markdown(
        "<div style='font-family:Syne,sans-serif;font-weight:700;"
        "font-size:0.8rem;text-transform:uppercase;letter-spacing:0.12em;"
        "color:#5a5870;margin-bottom:12px;'>01 — Upload File</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Drop a PDF, HTML, or CSV file",
        type=None,
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        return

    ext = _detect_file_type(uploaded_file.name)

    if ext is None:
        logger.warning(f"Unsupported file: '{uploaded_file.name}'")
        st.error(
            f"❌ `{uploaded_file.name}` is not supported. "
            "Please upload a **PDF**, **HTML**, or **CSV** file."
        )
        return

    icon, label = SUPPORTED_EXTENSIONS[ext]
    size_kb = round(uploaded_file.size / 1024, 1)
    logger.debug(
        f"File ready: '{uploaded_file.name}' | "
        f"type={label} | size={size_kb}KB"
    )

    st.markdown(
        f"<div class='file-badge'>"
        f"{icon} <strong>{uploaded_file.name}</strong>"
        f"<span class='file-type-pill'>{label}</span>"
        f"<span style='color:#3e3c52;margin-left:auto;'>"
        f"{size_kb} KB</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if st.button("⚡ Parse & Index"):
        _ingest_file(uploaded_file, ext, label, top_k, rerank_top_n)

    if st.session_state.total_chunks > 0:
        _render_ingestion_metrics()


def _ingest_file(
    uploaded_file,
    ext: str,
    label: str,
    top_k: int,
    rerank_top_n: int,
) -> None:
    """Parse, embed, and index *uploaded_file*.

    Args:
        uploaded_file: Streamlit ``UploadedFile`` object.
        ext (str): Detected file extension.
        label (str): Human-readable file type label.
        top_k (int): Retrieval candidate count.
        rerank_top_n (int): Final reranked result count.
    """
    try:
        store = _get_or_create_store(top_k, rerank_top_n)

        with st.spinner(f"Parsing {label}…"):
            docs = _parse_uploaded_file(uploaded_file, ext)

        with st.spinner("Ingesting into ChromaDB…"):
            store.ingest(docs)

        # Invalidate the cached graph so it sees the fresh collection
        st.session_state.rag_graph = None
        st.session_state.total_chunks += len(docs)

        if uploaded_file.name not in st.session_state.ingested_files:
            st.session_state.ingested_files.append(uploaded_file.name)

        logger.success(
            f"Indexed '{uploaded_file.name}' — {len(docs)} chunks | "
            f"total={st.session_state.total_chunks}"
        )
        st.success(
            f"✅ Indexed **{len(docs)} chunks** from "
            f"`{uploaded_file.name}`"
        )

    except Exception as exc:
        logger.exception(f"Indexing failed: {exc}")
        st.error(f"❌ Failed to index file: {exc}")


def _render_ingestion_metrics() -> None:
    """Render the total-chunks and files-indexed metric cards."""
    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>"
            f"{st.session_state.total_chunks}</div>"
            f"<div class='metric-label'>total chunks</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>"
            f"{len(st.session_state.ingested_files)}</div>"
            f"<div class='metric-label'>files indexed</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_query_column(top_k: int, rerank_top_n: int) -> None:
    """Render the question / answer section in the right column.

    Args:
        top_k (int): Retrieval candidate count.
        rerank_top_n (int): Final reranked result count.
    """
    st.markdown(
        "<div style='font-family:Syne,sans-serif;font-weight:700;"
        "font-size:0.8rem;text-transform:uppercase;letter-spacing:0.12em;"
        "color:#5a5870;margin-bottom:12px;'>02 — Ask a Question</div>",
        unsafe_allow_html=True,
    )

    query = st.text_area(
        "Query",
        placeholder="Ask anything about your documents…",
        label_visibility="collapsed",
        height=110,
    )

    ask_clicked = st.button(
        "🤖 Ask (RAG + Groq)",
        disabled=not bool(query and query.strip()),
    )

    if not (ask_clicked and query and query.strip()):
        return

    clean_query = query.strip()

    if st.session_state.store is None:
        logger.warning("Ask attempted with no documents indexed")
        st.warning("⚠️ No documents indexed yet. Upload a file first.")
        return

    logger.info(f"RAG query submitted: '{clean_query}'")

    try:
        store = _get_or_create_store(top_k, rerank_top_n)
        rag = _get_or_create_rag_graph(store)

        with st.spinner("Retrieving → Grading → Generating with Groq…"):
            result = rag.run(clean_query)

        st.session_state.last_answer = result.get("answer", "")
        st.session_state.last_results = result.get("documents", [])
        st.session_state.last_query = clean_query

        logger.success(
            f"RAG complete — "
            f"docs={len(st.session_state.last_results)} | "
            f"query='{clean_query}'"
        )

    except Exception as exc:
        logger.exception(f"RAG pipeline failed: {exc}")
        st.error(f"❌ RAG pipeline failed: {exc}")


def _render_results() -> None:
    """Render the generated answer and supporting source chunks."""
    if not st.session_state.last_answer and not st.session_state.last_results:
        return

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-family:Syne,sans-serif;font-weight:700;"
        f"font-size:0.8rem;text-transform:uppercase;letter-spacing:0.12em;"
        f"color:#5a5870;margin-bottom:20px;'>"
        f"03 — Answer for &nbsp;"
        f"<span style='color:#c8b8ff;'>"
        f"\"{st.session_state.last_query}\"</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.last_answer:
        st.markdown(
            f"<div class='answer-box'>"
            f"{st.session_state.last_answer}"
            f"</div>",
            unsafe_allow_html=True,
        )

    if not st.session_state.last_results:
        return

    st.markdown(
        "<div style='font-family:Syne,sans-serif;font-size:0.72rem;"
        "text-transform:uppercase;letter-spacing:0.1em;color:#3e3c52;"
        "margin-bottom:12px;'>Supporting chunks</div>",
        unsafe_allow_html=True,
    )

    for rank, doc in enumerate(st.session_state.last_results, 1):
        score = doc.metadata.get("rerank_score", "N/A")
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        doc_type = doc.metadata.get("type", "unknown").upper()
        preview = doc.page_content[:500].strip()

        try:
            score_display = f"{float(score):.4f}"
        except (ValueError, TypeError):
            score_display = score

        logger.debug(
            f"Result #{rank} | score={score_display} | "
            f"source={source} | type={doc_type}"
        )

        st.markdown(
            f"<div class='result-card'>"
            f"<div class='result-rank'>Chunk #{rank}</div>"
            f"<div class='result-score'>score {score_display}</div>"
            f"<div class='result-content'>{preview}"
            f"{'…' if len(doc.page_content) > 500 else ''}</div>"
            f"<div class='result-meta'>"
            f"<span>📁 {source}</span>"
            f"<span>🏷 {doc_type}</span>"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the Streamlit RAG application."""
    logger.info("RAG Search app starting up")
    _init_session_state()
    top_k, rerank_top_n = _render_sidebar()

    st.markdown(
        "<div class='rag-header'>RAG Search</div>"
        "<div class='rag-subtitle'>"
        "Upload → Index → Retrieve → Grade → Generate"
        "</div>",
        unsafe_allow_html=True,
    )

    col_upload, col_query = st.columns([1, 1], gap="large")

    with col_upload:
        _render_upload_column(top_k, rerank_top_n)

    with col_query:
        _render_query_column(top_k, rerank_top_n)

    _render_results()


if __name__ == "__main__":
    main()
