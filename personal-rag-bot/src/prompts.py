"""Prompt templates.

Defines `SYSTEM_PROMPT`, a template taking `{profile}` (the always-on
identity block), and `RAG_PROMPT`, a `PromptTemplate` with input variables
`context` (retrieved long-term memory), `history` (short-term conversation
buffer), and `question`.

Imports: `langchain_core.prompts.PromptTemplate`.
Imported by: `src/chatbot.py`.
"""

from __future__ import annotations

from langchain_core.prompts import PromptTemplate

SYSTEM_PROMPT = (
    "You are a personal assistant. Here is what you always know about the "
    "user:\n{profile}\n"
    "Use this plus the retrieved context below to answer. If neither answers "
    "the question, say you don't know. Be concise and natural."
)

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "history", "question"],
    template=(
        "Retrieved context:\n{context}\n\n"
        "Conversation so far:\n{history}\n\n"
        "Question: {question}"
    ),
)
