from agent import run_agent
from logger import logger

def main():
    logger.info("Starting React Agent")
    query = input("Enter your query: ")
    response = run_agent(query)
    print(f"Response: {response}")

if __name__ == "__main__":
    main()
