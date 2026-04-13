import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models.base import init_chat_model
from Tools.tools import calculate

load_dotenv()
model = init_chat_model(model="qwen/qwen3-32b", model_provider="xai")
agent = create_agent(model=model, tools=[calculate], system_prompt="you are a good mentor")
response = agent.invoke({"message": "hello how are you?"})
print(response.content)


