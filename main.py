import asyncio
import streamlit as st

from dotenv import load_dotenv
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    SummaryIndex,
)
from llama_index.core.agent.workflow import FunctionAgent, AgentStream
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI

load_dotenv()

# Create a RAG tool using LlamaIndex
storage_context = StorageContext.from_defaults(persist_dir="storage")
documents = SimpleDirectoryReader("documents").load_data()

search_index = load_index_from_storage(storage_context)
search_query_engine = search_index.as_query_engine()
summary_index = SummaryIndex.from_documents(documents)
summary_query_engine = summary_index.as_query_engine(response_mode="tree_summarize")


# Define a function to search documents
async def search_documents(query: str) -> str:
    response = await search_query_engine.aquery(query)
    return str(response)


# Define a function to summarize documents
async def summarize_documents(query: str) -> str:
    response = await summary_query_engine.aquery(query)
    return str(response)


# Create a tool for the agent
agent = FunctionAgent(
    tools=[search_documents, summarize_documents],
    llm=OpenAI(model="gpt-4o-mini"),
    system_prompt="""You are a helpful assistant that can perform calculations
    and search through documents to answer questions. You also summarize the documents
    and provide insights based on the content.""",
    stream=True,
)

# create context
ctx = Context(agent)


# Streamlit chat interface
def streamlit_chat():
    st.title("F1 Docs Bot")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    user_input = st.chat_input("Ask a question about the documents...")

    # Process new user input before rendering messages
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state["pending_user_input"] = user_input

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # If there is a pending user input, generate assistant response
    if "pending_user_input" in st.session_state:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            response_text = ""

            async def get_stream():
                handler = agent.run(
                    user_msg=st.session_state["pending_user_input"], ctx=ctx
                )
                async for event in handler.stream_events():
                    if isinstance(event, AgentStream):
                        nonlocal response_text
                        response_text += event.delta
                        response_placeholder.markdown(response_text)

            asyncio.run(get_stream())
            st.session_state.messages.append(
                {"role": "assistant", "content": response_text}
            )
        # Remove pending input so it doesn't re-trigger
        del st.session_state["pending_user_input"]


if __name__ == "__main__":
    streamlit_chat()
