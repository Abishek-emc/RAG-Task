import os
from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()
agent = create_agent(model = "qwen/qwen3-32b",system_prompt = "you are a good mentor")
#agent = agent.bind_tools([])
response = agent.invoke({"message":"hello how are you?"})
print(response.content)


