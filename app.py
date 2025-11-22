# app.py

import streamlit as st
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage

# Import the LangGraph agent object from qc_agent.py
from qc_agent import agent

load_dotenv()

# ---------------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Quality Control AI Assistant",
    page_icon="🛠️",
    layout="wide",
)

# ---------------------------------------------------------
# Custom Styling (Olive / Professional)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --olive-bg: #f3f4f1;
        --olive-deep: #2f4f38;
        --olive-mid: #4f6f54;
        --olive-light: #d4dfd4;
        --border-light: #d8ddd8;
        --text-main: #222222;
    }

    body {
        background-color: var(--olive-bg);
        color: var(--text-main);
    }

    .main {
        background-color: var(--olive-bg);
    }

    /* Title */
    .qc-title {
        font-size: 1.9rem;
        font-weight: 700;
        color: var(--olive-deep);
        margin-bottom: 0.25rem;
    }

    .qc-subtitle {
        font-size: 0.98rem;
        color: #555;
        margin-bottom: 1.5rem;
    }

    /* Chat card */
    .chat-shell {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        border: 1px solid var(--border-light);
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.05);
        min-height: 420px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid var(--border-light);
    }

    .sidebar-title {
        font-weight: 650;
        font-size: 1.05rem;
        color: var(--olive-deep);
        margin-bottom: 0.4rem;
    }

    .sidebar-section {
        font-size: 0.9rem;
        color: #444;
    }

    .sidebar-badge {
        display: inline-block;
        background-color: var(--olive-light);
        color: var(--olive-deep);
        border-radius: 999px;
        padding: 0.15rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }

    /* Chat bubbles (slight tint) */
    .stChatMessageUser {
        background-color: #e9f2e6 !important;
    }

    .stChatMessageAssistant {
        background-color: #ffffff !important;
    }

    /* Chat input border */
    .stChatInput textarea {
        border-radius: 12px !important;
        border: 1px solid var(--olive-light) !important;
    }

    .context-caption {
        font-size: 0.8rem;
        color: #777;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">🛠️ Quality Control AI Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-badge">
            Production-grade · Multi-model · RAG
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-section">
        This assistant combines:
        <ul>
            <li><b>Defect Probability Model</b> – batch-level risk</li>
            <li><b>Root Cause Classifier</b> – MATERIAL / MACHINE / HUMAN / ENV</li>
            <li><b>Risk Forecast Model</b> – upcoming shift risk</li>
            <li><b>RAG over process & model docs</b></li>
        </ul>
        The LLM:
        <ul>
            <li>Decides when to call ML models</li>
            <li>Or when to answer from documentation (RAG)</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown(
        """
        <div class="sidebar-section">
        <b>Examples you can try:</b>
        <ul>
            <li>"Explain what defect probability means."</li>
            <li>"Given these batch values, predict defect risk."</li>
            <li>"We saw high vibration & temp deviation, what's the root cause?"</li>
            <li>"Using last 24h metrics, what is the risk for next shift?"</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-section">Conversation memory: last <b>5 messages</b> are used as context on every turn.</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# Session State for Chat History
# ---------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history: List[Dict[str, Any]] = []

# ---------------------------------------------------------
# Helper to extract text from agent result
# ---------------------------------------------------------
def extract_assistant_text(agent_result: Dict[str, Any]) -> str:
    messages = agent_result.get("messages", [])
    if not messages:
        return "I couldn't generate a response."

    last: BaseMessage = messages[-1]
    content = getattr(last, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    text_parts.append(str(part["text"]))
                elif "content" in part:
                    text_parts.append(str(part["content"]))
                else:
                    text_parts.append(str(part))
            else:
                txt = getattr(part, "text", None)
                if txt is not None:
                    text_parts.append(str(txt))
                else:
                    text_parts.append(str(part))
        if text_parts:
            return "\n".join(text_parts)
        return str(content)

    return str(content)

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown('<div class="qc-title">Quality Control AI Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="qc-subtitle">LLM + ML models + RAG, wrapped as a production-style assistant for manufacturing quality use cases.</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Chat Container
# ---------------------------------------------------------
with st.container():
    st.markdown('<div class="chat-shell">', unsafe_allow_html=True)

    # Render existing history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about defect risk, root cause, forecast, or how the system works...")

    if user_input:
        # 1) Use last 5 messages as memory
        history_window = st.session_state.chat_history[-5:]

        # 2) Show user message
        with st.chat_message("user"):
            st.markdown(user_input)

        # 3) Call LangGraph agent directly
        with st.chat_message("assistant"):
            with st.spinner("Analyzing with ML models and documentation..."):
                try:
                    lg_messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in history_window
                    ] + [{"role": "user", "content": user_input}]

                    result_state = agent.invoke({"messages": lg_messages})
                    assistant_text = extract_assistant_text(result_state)
                except Exception as e:
                    assistant_text = f"Something went wrong while processing your request:\n\n`{e}`"

                st.markdown(assistant_text)

        # 4) Update history
        st.session_state.chat_history.append(
            {"role": "user", "content": user_input}
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": assistant_text}
        )

    st.markdown(
        '<div class="context-caption">Note: The assistant uses your last 5 messages as context for each response, for focused, memory-aware answers.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)
