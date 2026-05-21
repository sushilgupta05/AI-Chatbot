from __future__ import annotations

import os
import tempfile
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_pinecone import PineconeVectorStore
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg_pool import ConnectionPool
import requests

# NEW IMPORT: Pydantic for unbreakable tool schemas
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEndpointEmbeddings

load_dotenv()

# -------------------
# 1. LLM + Embeddings
# -------------------
llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

hf_token = os.environ.get("HUGGINGFACE_API_KEY")
if not hf_token:
    raise ValueError("HUGGINGFACE_API_KEY environment variable is missing.")

embeddings = HuggingFaceEndpointEmbeddings(
    model="BAAI/bge-small-en-v1.5",
    task="feature-extraction",
    huggingfacehub_api_token=hf_token,
)

# -------------------
# 2. Cloud Vector Store 
# -------------------
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "multi-agent")
_THREAD_METADATA: Dict[str, dict] = {}

def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=PINECONE_INDEX_NAME,
            namespace=str(thread_id)
        )

        meta_info = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
        _THREAD_METADATA[str(thread_id)] = meta_info
        return meta_info

    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

# -------------------
# 3. Agent Tools (With Strict Pydantic Schemas)
# -------------------

class SearchInput(BaseModel):
    query: str = Field(description="The specific web search query string.")

_raw_search = DuckDuckGoSearchRun(region="us-en")

@tool(args_schema=SearchInput)
def search_tool(query: str) -> str:
    """Search the web for current events, definitions, and live data."""
    try:
        return _raw_search.invoke(query)
    except Exception as e:
        return f"Search failed: {str(e)}"


class CalcInput(BaseModel):
    first_num: float = Field(description="The first number.")
    second_num: float = Field(description="The second number.")
    operation: str = Field(description="The mathematical operation: 'add', 'sub', 'mul', or 'div'.")

@tool(args_schema=CalcInput)
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform basic arithmetic."""
    try:
        if operation == "add": return {"result": first_num + second_num}
        elif operation == "sub": return {"result": first_num - second_num}
        elif operation == "mul": return {"result": first_num * second_num}
        elif operation == "div":
            if second_num == 0: return {"error": "Division by zero."}
            return {"result": first_num / second_num}
        return {"error": f"Unsupported operation '{operation}'"}
    except Exception as e:
        return {"error": str(e)}


class StockInput(BaseModel):
    symbol: str = Field(description="The stock ticker symbol, e.g., AAPL.")

@tool(args_schema=StockInput)
def get_stock_price(symbol: str) -> dict:
    """Fetch latest stock price for a given ticker symbol."""
    api_key = os.environ.get("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {"error": "Alpha Vantage API key not configured."}
    
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    r = requests.get(url)
    return r.json()


class RAGInput(BaseModel):
    query: str = Field(description="The specific question to ask about the uploaded document.")

@tool(args_schema=RAGInput)
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Retrieve relevant information from the uploaded PDF to answer the user's query."""
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return {"error": "thread_id missing. Cannot perform vector search."}

    vector_store = PineconeVectorStore(index_name=PINECONE_INDEX_NAME, embedding=embeddings)
    
    try:
        docs = vector_store.similarity_search(query, k=4, namespace=str(thread_id))
        if not docs:
            return {"error": "No documents found. Ask the user to upload a PDF."}
        
        return {
            "query": query,
            "context": [doc.page_content for doc in docs],
            "metadata": [doc.metadata for doc in docs]
        }
    except Exception as e:
        return {"error": f"Failed to retrieve documents: {str(e)}"}


tools = [search_tool, get_stock_price, calculator, rag_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 4. State & Nodes
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState, config=None):
    # System Guardrails: Explicitly tell the LLM when NOT to use tools.
    system_message = SystemMessage(
        content=(
            "You are a versatile, multi-utility AI assistant. Follow these routing rules strictly:\n"
            "1. For general knowledge, recipes, basic coding, or facts: Answer directly from your internal knowledge. DO NOT use the search tool.\n"
            "2. For live data, current events, or recent news: Use the `search_tool`.\n"
            "3. For questions about uploaded documents: Use the `rag_tool`.\n"
            "4. For math equations: Use the `calculator`.\n"
            "5. For stock market data: Use `get_stock_price`."
            "CRITICAL: If the user's input is fragmented, ambiguous, or lacks context (e.g., 'Right now, which is ?'), DO NOT use any tools. Ask the user for clarification directly."
        )
    )

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}

tool_node = ToolNode(tools)

# -------------------
# 5. Cloud Checkpointer
# -------------------
DB_URI = os.environ.get("POSTGRES_URI")
if not DB_URI:
    raise ValueError("POSTGRES_URI environment variable is missing.")

connection_pool = ConnectionPool(
    conninfo=DB_URI,
    max_size=20,
    min_size=0,           
    max_idle=30,          
    kwargs={"autocommit": True}
)

checkpointer = PostgresSaver(connection_pool)
checkpointer.setup() 

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 6. Helpers
# -------------------
def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})


# -------------------
# 7. UI Helpers
# -------------------
import re  # Add this at the top of your file if it isn't there already

# ... (rest of your backend code) ...

# -------------------
# 7. UI Helpers
# -------------------
def generate_chat_title(user_text: str, ai_text: str) -> str:
    """Generates a concise title for the sidebar based on the first interaction."""
    try:
        from langchain_core.messages import HumanMessage
        
        prompt = (
            "Create a short, 3-to-5 word title for a conversation that starts with this context. "
            f"User asked: '{user_text}'. AI replied: '{ai_text}'. "
            "Only return the title, no quotes, no punctuation, and no extra conversational text."
        )
        
        response = llm.invoke([HumanMessage(content=prompt)])
        raw_output = response.content
        
        # THE FIX: Strip out the entire <think> block and anything inside it
        clean_title = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL)
        
        # Clean up any leftover whitespace, newlines, or quotes
        return clean_title.strip(' \n"')
        
    except Exception:
        # Fallback if the API fails
        return user_text[:11] + "..."