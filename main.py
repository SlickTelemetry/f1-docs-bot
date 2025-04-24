import asyncio

from dotenv import load_dotenv
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.agent.workflow import FunctionAgent, AgentStream
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI

load_dotenv()

# Create a RAG tool using LlamaIndex
storage_context = StorageContext.from_defaults(persist_dir="storage")
documents = SimpleDirectoryReader("documents").load_data()
# index = VectorStoreIndex.from_documents(documents)
index = load_index_from_storage(storage_context)
query_engine = index.as_query_engine()


# Create a storage context
index.storage_context.persist("storage")


# Define a function to search documents
async def search_documents(query: str) -> str:
    """2025 FORMULA 1 TECHNICAL REGULATIONS"""
    response = await query_engine.aquery(query)
    return str(response)


# Create a tool for the agent
agent = FunctionAgent(
    tools=[search_documents],
    llm=OpenAI(model="gpt-4o-mini"),
    system_prompt="""You are a helpful assistant that can perform calculations
    and search through documents to answer questions. You you also summarize the documents
    and provide insights based on the content.""",
    stream=True,
)

# create context
ctx = Context(agent)


async def main():
    handler = agent.run(user_msg="What is this document about?")

    async for event in handler.stream_events():
        if isinstance(event, AgentStream):
            print(event.delta, end="", flush=True)


# Run the agent
if __name__ == "__main__":
    asyncio.run(main())
