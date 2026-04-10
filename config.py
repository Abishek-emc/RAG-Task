"""Configuration settings for RAG application."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# Base Configuration
# ============================================================================

# Project root directory
BASE_DIR = Path(__file__).parent.resolve()

# ============================================================================
# API Configuration
# ============================================================================

# Groq API key - use environment variable or fallback
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# LLM Model configuration
LLM_MODEL: str = os.getenv("LLM_MODEL", "mixtral-8x7b-32768")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))

# ============================================================================
# Database Configuration
# ============================================================================

# ChromaDB persistence directory
PERSIST_DIR: str = os.getenv("PERSIST_DIR", "./chroma_db")

# ChromaDB collection name
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "rag-documents")

# ============================================================================
# Vector Store Configuration
# ============================================================================

# Embedding model
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Embedding dimension
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))

# Number of documents to retrieve
NUM_RETRIEVE: int = int(os.getenv("NUM_RETRIEVE", "5"))

# ============================================================================
# RAG Pipeline Configuration
# ============================================================================

# Grade threshold for document relevance (0-1)
GRADE_THRESHOLD: float = float(os.getenv("GRADE_THRESHOLD", "0.5"))

# Maximum number of tokens in response
MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "1024"))

# ============================================================================
# File Parser Configuration
# ============================================================================

# Supported file extensions
SUPPORTED_EXTENSIONS: dict[str, tuple[str, str]] = {
    "pdf": ("📄", "PDF Document"),
    "html": ("🌐", "HTML File"),
    "htm": ("🌐", "HTML File"),
    "csv": ("📊", "CSV Spreadsheet"),
}

# Maximum file upload size (in MB)
MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))

# ============================================================================
# Logging Configuration
# ============================================================================

# Log directory
LOG_DIR: str = os.getenv("LOG_DIR", "./logs")

# Log level
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# ============================================================================
# Streamlit Configuration
# ============================================================================

# Page title
PAGE_TITLE: str = "RAG Search"

# Page icon
PAGE_ICON: str = "🔍"

# ============================================================================
# Application Settings
# ============================================================================

# Debug mode
DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"

# Cache responses
CACHE_RESPONSES: bool = os.getenv("CACHE_RESPONSES", "True").lower() == "true"

# Cache TTL in seconds
CACHE_TTL: int = int(os.getenv("CACHE_TTL", "3600"))
