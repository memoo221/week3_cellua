"""Streamlit UI for personal-rag-bot.

Wraps `src.chatbot.PersonalChatbot` in a chat interface: renders the
conversation history, sends new messages through `ask_with_sources`, and
shows which source files backed each answer. The chatbot instance is built
once per session via `st.session_state` (mirrors what `scripts/chat.py`
does for the terminal REPL).

Imports: `streamlit`, `src.chatbot.PersonalChatbot`, `config.settings.get_settings`.
Run as: `streamlit run app.py`.
"""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from src.chatbot import PersonalChatbot

st.set_page_config(page_title="Personal RAG Bot", page_icon="🧠")


@st.cache_resource(show_spinner="Loading profile, embeddings, and vector store...")
def load_chatbot() -> PersonalChatbot:
    """Build the chatbot once per Streamlit process.

    Returns:
        A ready-to-use `PersonalChatbot` instance.
    """
    settings = get_settings()
    return PersonalChatbot(settings)


st.title("🧠 Personal RAG Bot")

try:
    bot = load_chatbot()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Session")
    if st.button("Reset conversation"):
        bot.reset()
        st.session_state.messages = []
        st.rerun()
    show_sources = st.checkbox("Show sources", value=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and show_sources and message.get("sources"):
            st.caption("Sources: " + ", ".join(message["sources"]))

question = st.chat_input("Ask me anything about myself...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = bot.ask_with_sources(question)
        st.write(answer)
        if show_sources and sources:
            st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
