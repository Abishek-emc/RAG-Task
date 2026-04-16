import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
LANGCHAIN_API_KEY = os.getenv('LANGCHAIN_API_KEY')
LANGCHAIN_TRACING_V2 = os.getenv('LANGCHAIN_TRACING_V2', 'false')
LANGCHAIN_PROJECT = os.getenv('LANGCHAIN_PROJECT', 'react-agent')

# Validate required keys
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is required. Please set it in .env file.")

# Agent configuration
MODEL_NAME = 'llama-3.1-8b-instant'  # Groq model

# LangSmith is optional
USE_LANGSMITH = bool(LANGCHAIN_API_KEY) and LANGCHAIN_TRACING_V2.lower() == 'true'