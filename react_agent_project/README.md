# React Agent with Groq

A modular React agent built with LangChain, using the Groq model. The agent has three tools: web search, calculator, and a knowledge base retriever. Includes logging and optional LangSmith integration for observability.

## Features

- **Modular Design**: Separated concerns with config, logger, tools, and agent modules.
- **Three Tools**:
  - Web Search: Uses DuckDuckGo for searching the web.
  - Calculator: Evaluates mathematical expressions.
  - Retriever: Searches a local knowledge base using FAISS vector store.
- **Logging**: Comprehensive logging to console and file.
- **LangSmith Integration**: Optional LLM observability and evaluation.
- **PEP 8 Compliant**: Follows Python coding standards.

## Setup

1. Install uv if not already installed:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone or navigate to the project directory.

3. Install dependencies:
   ```bash
   uv sync
   ```

4. Set up environment variables in `.env`:
   ```
   GROQ_API_KEY=your_actual_groq_api_key
   LANGCHAIN_API_KEY=your_actual_langsmith_api_key  # Optional
   LANGCHAIN_TRACING_V2=true  # Optional
   LANGCHAIN_PROJECT=react-agent  # Optional
   ```

## Usage

Run the agent:
```bash
uv run python main.py
```

Enter your query when prompted. The agent will use the appropriate tools to answer.

## Project Structure

- `agent.py`: Main agent setup and execution.
- `tools.py`: Definition of the three tools.
- `config.py`: Configuration management.
- `logger.py`: Logging setup.
- `main.py`: Entry point for running the agent.

## Requirements

- Python 3.12+
- uv for dependency management
- API key for Groq and optionally LangSmith