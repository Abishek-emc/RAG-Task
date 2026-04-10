# RAG Search

A modular Retrieval-Augmented Generation (RAG) application built with:

- **LangGraph** — stateful retrieve → grade → generate pipeline
- **Groq** — fast LLM inference (`mixtral-8x7b-32768`)
- **ChromaDB** — persistent local vector store
- **Sentence Transformers** — embeddings + cross-encoder reranking
- **Streamlit** — interactive web UI
- **Loguru** — structured logging throughout

---

## Project structure

```
rag-search/
├── app.py                        # Streamlit entry point
├── pyproject.toml                # uv / hatchling project config
├── .python-version               # pinned to 3.12
├── .pre-commit-config.yaml
├── .gitignore
├── logs/                         # auto-created at runtime
├── chroma_db/                    # auto-created at runtime
└── modules/
    ├── __init__.py
    ├── logger.py                 # centralised Loguru factory
    ├── parsers/
    │   ├── __init__.py
    │   ├── base.py               # BaseParser ABC
    │   ├── pdf_parser.py         # Marker-based PDF → Markdown
    │   ├── html_parser.py        # UnstructuredHTMLLoader
    │   ├── csv_parser.py         # pandas row-batching
    │   └── file_parser.py        # facade / extension router
    ├── vectorstore/
    │   ├── __init__.py
    │   ├── embedder.py           # SentenceTransformer embedding fn
    │   ├── reranker.py           # CrossEncoder wrapper
    │   └── store.py              # VectorStore (ingest + retrieve)
    └── rag/
        ├── __init__.py
        ├── state.py              # RAGState TypedDict
        ├── prompts.py            # GRADE_PROMPT, GENERATE_PROMPT
        ├── nodes.py              # retrieve / grade / generate node fns
        └── graph.py              # RAGGraph — compiles the StateGraph
```

---

## Quickstart

### 1. Install uv

```bash
curl -Ls https://astral.sh/uv/install.sh | sh
```

### 2. Create the environment and install dependencies

```bash
uv sync
```

### 3. Run the app

```bash
uv run streamlit run app.py
```

---

## RAG pipeline

```
User question
     │
     ▼
┌─────────────┐     ChromaDB cosine search (top_k)
│  retrieve   │ ──────────────────────────────────▶  candidate chunks
└─────────────┘
     │
     ▼
┌─────────────┐     Groq LLM — binary relevance verdict per chunk
│   grade     │ ──────────────────────────────────▶  relevant chunks only
└─────────────┘
     │
     ▼
┌─────────────┐     Groq LLM — grounded answer from context
│  generate   │ ──────────────────────────────────▶  final answer
└─────────────┘
```

---

## Supported file types

| Extension | Parser            |
|-----------|-------------------|
| `.pdf`    | Marker (PDF → MD) |
| `.html`   | UnstructuredHTML  |
| `.htm`    | UnstructuredHTML  |
| `.csv`    | pandas            |

---

## Logging

All modules share a single Loguru configuration defined in
`modules/logger.py`. Logs are written to:

- **stdout** — `DEBUG` and above, colourised
- **`logs/app.log`** — `INFO` and above, rotating (10 MB), 7-day retention
