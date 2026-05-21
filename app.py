import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage

from backend import (
    chatbot,
    ingest_pdf,
    thread_document_metadata,
    generate_chat_title
)

st.set_page_config(page_title="General Agentic Assistant", page_icon="🤖")

# =========================== Utilities ===========================
def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []
    # Tell the new title dictionary this is a fresh chat
    st.session_state["chat_titles"][thread_id] = "Untitled Chat"

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])

# NOTE: I completely deleted the old `get_thread_title()` function here 
# because your backend AI now handles this dynamically!

# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
threads = st.session_state["chat_threads"][::-1]
selected_thread = None

# ============================ Sidebar ============================
st.sidebar.title("Multi-Utility Agent")
st.sidebar.markdown(f"**Session ID:** `{thread_key[:8]}...`")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Document Context")

if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.success(
        f"Active: `{latest_doc.get('filename')}` "
        f"({latest_doc.get('chunks')} chunks)"
    )
else:
    st.sidebar.info("No PDF indexed for this session.")

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF to Pinecone", type=["pdf"])
if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.info(f"`{uploaded_pdf.name}` is already indexed.")
    else:
        with st.sidebar.status("Extracting & Indexing to Cloud...", expanded=True) as status_box:
            summary = ingest_pdf(
                uploaded_pdf.getvalue(),
                thread_id=thread_key,
                filename=uploaded_pdf.name,
            )
            thread_docs[uploaded_pdf.name] = summary
            status_box.update(label="✅ Cloud Indexing Complete", state="complete", expanded=False)
            st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Conversation History")
if not threads:
    st.sidebar.write("No past conversations.")
else:
    for t_id in threads:
        # Fetch the clean, AI-generated title directly from our dictionary
        button_label = st.session_state["chat_titles"].get(t_id, "Untitled Chat")
        
        if st.sidebar.button(f"📄 {button_label}", key=f"side-thread-{t_id}", use_container_width=True):
            selected_thread = t_id

# ============================ Main Layout ========================
st.title("General Agentic Assistant")
st.caption("Powered by LangGraph, Open-Source LLMs, Pinecone, and PostgreSQL")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask a general question, upload a doc, or calculate something...")

if user_input:
    # NOTE: I completely deleted the old truncation logic here!

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "agent_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            try:
                for message_chunk, _ in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode="messages",
                ):
                    if isinstance(message_chunk, ToolMessage):
                        tool_name = getattr(message_chunk, "name", "tool")
                        if status_holder["box"] is None:
                            status_holder["box"] = st.status(
                                f"⚙️ Agent invoking `{tool_name}` ...", expanded=True
                            )
                        else:
                            status_holder["box"].update(
                                label=f"⚙️ Agent invoking `{tool_name}` ...",
                                state="running",
                                expanded=True,
                            )

                    if isinstance(message_chunk, AIMessage) and message_chunk.content:
                        yield message_chunk.content
                        
            except Exception:
                # The ultimate safety net in case of API hallucination
                yield "\n\n*(I encountered a brief formatting error with the external API while trying to use my tools. Could you please ask that one more time?)*"

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            if "formatting error" in ai_message:
                status_holder["box"].update(
                    label="⚠️ Agent encountered an API error", state="error", expanded=False
                )
            else:
                status_holder["box"].update(
                    label="✅ Agent processing complete", state="complete", expanded=False
                )

    if ai_message:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )
        
        # --- DYNAMIC TITLE GENERATION ---
        # Generate the title only on the first exchange
        if len(st.session_state["message_history"]) == 2:
            new_title = generate_chat_title(user_input, ai_message)
            st.session_state["chat_titles"][st.session_state["thread_id"]] = new_title
            st.rerun()

# ============================ Thread Loading Logic ========================
if selected_thread:
    st.session_state["thread_id"] = selected_thread
    messages = load_conversation(selected_thread)

    temp_messages = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue
        if isinstance(msg, ToolMessage):
            continue
            
        if isinstance(msg, AIMessage) and not msg.content:
            continue

        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        temp_messages.append({"role": role, "content": msg.content})
        
    st.session_state["message_history"] = temp_messages
    st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
    st.rerun()