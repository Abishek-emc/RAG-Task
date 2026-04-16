from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import Tool
from config import GROQ_API_KEY, LANGCHAIN_API_KEY, LANGCHAIN_TRACING_V2, LANGCHAIN_PROJECT, MODEL_NAME, USE_LANGSMITH
from tools import web_search, retriever_tool
from logger import logger
import math
import os

# Set LangSmith environment variables if enabled
if USE_LANGSMITH:
    os.environ['LANGCHAIN_API_KEY'] = LANGCHAIN_API_KEY
    os.environ['LANGCHAIN_TRACING_V2'] = LANGCHAIN_TRACING_V2
    os.environ['LANGCHAIN_PROJECT'] = LANGCHAIN_PROJECT

# Initialize LLM
llm = ChatGroq(
    temperature=0,
    groq_api_key=GROQ_API_KEY,
    model_name=MODEL_NAME
)

# Define calculator tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        # Use eval for simplicity, but in production use safer method
        result = eval(expression, {"__builtins__": None}, {
            'math': math,
            'sqrt': math.sqrt,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'pi': math.pi,
            'e': math.e
        })
        return str(result)
    except Exception as e:
        return f"Error: {e}"

calculator = Tool.from_function(
    func=calculate,
    name="Calculator",
    description="Useful for when you need to answer questions about math. Input should be a mathematical expression."
)

# Tools list
tools = [web_search, calculator, retriever_tool]

# Create agent
agent = create_agent(
    model=f"groq:{MODEL_NAME}",
    tools=tools,
    system_prompt="You are a helpful assistant that can use tools to answer questions."
)

def run_agent(query: str) -> str:
    """Run the agent with LangSmith tracking if enabled."""
    logger.info(f"Running agent with query: {query}")
    try:
        response = agent.invoke({"messages": [HumanMessage(content=query)]})
        logger.info("Agent execution successful")
        return response["messages"][-1].content
    except Exception as e:
        logger.error(f"Agent execution failed: {e}")
        raise