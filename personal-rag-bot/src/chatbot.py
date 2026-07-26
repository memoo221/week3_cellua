"""Top-level chatbot orchestration.

Defines `PersonalChatbot`, which wires together the LLM (`src.llm`), the
always-on profile block (`src.profile`), the long-term memory retriever
(`src.retriever.Retriever`), short-term conversation memory
(`src.memory.ChatMemory`), and prompt templates (`src.prompts`) into a
single `ask(question)` interface.

Imports: `langchain_core.messages.HumanMessage`,
`langchain_core.messages.SystemMessage`, `src.llm.build_llm`,
`src.profile.load_profile`, `src.profile.render_profile`,
`src.retriever.Retriever`, `src.vectorstore.load_vectorstore`,
`src.vectorstore.vectorstore_exists`, `src.embedder.get_embeddings`,
`src.memory.ChatMemory`, `src.prompts.SYSTEM_PROMPT`,
`src.prompts.RAG_PROMPT`, `config.settings.Settings`.
Imported by: `scripts/chat.py`, `tests/test_chatbot.py`.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import Settings
from src.embedder import get_embeddings
from src.llm import build_llm
from src.memory import ChatMemory
from src.profile import load_profile, render_profile
from src.prompts import RAG_PROMPT, SYSTEM_PROMPT
from src.retriever import Retriever
from src.vectorstore import load_vectorstore, vectorstore_exists


class PersonalChatbot:
    """Orchestrates the LLM, profile, retriever, and memory into one chat API."""

    def __init__(self, settings: Settings) -> None:
        """Load the profile once, build the LLM, and open the vector store.

        Args:
            settings: Application settings.

        Raises:
            RuntimeError: if no Chroma collection has been built yet.
        """
        self.settings = settings
        self.profile = render_profile(load_profile(settings.profile_path))
        self.llm = build_llm(settings)

        if not vectorstore_exists(settings):
            raise RuntimeError(
                "No vector store found. Run `python scripts/ingest.py` first."
            )

        embeddings = get_embeddings(settings)
        vectorstore = load_vectorstore(embeddings, settings)
        self.retriever = Retriever(vectorstore, settings.top_k)
        self.memory = ChatMemory(settings.memory_window)

    def ask(self, question: str) -> str:
        """Answer a question using retrieved context, profile, and history.

        Args:
            question: The user's question.

        Returns:
            The assistant's response text.
        """
        results = self.retriever.search(question)
        context = self.retriever.format_context(results)

        system = SYSTEM_PROMPT.format(profile=self.profile)
        rendered = RAG_PROMPT.format(
            context=context, history=self.memory.as_text(), question=question
        )

        response = self.llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=rendered)]
        )

        self.memory.add_user(question)
        self.memory.add_ai(response.content)
        return response.content

    def ask_with_sources(self, question: str) -> tuple[str, list[str]]:
        """Answer a question and report which source files were used.

        Args:
            question: The user's question.

        Returns:
            A tuple of (answer text, deduplicated list of source file names).
        """
        results = self.retriever.search(question)
        context = self.retriever.format_context(results)

        system = SYSTEM_PROMPT.format(profile=self.profile)
        rendered = RAG_PROMPT.format(
            context=context, history=self.memory.as_text(), question=question
        )

        response = self.llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=rendered)]
        )

        self.memory.add_user(question)
        self.memory.add_ai(response.content)

        sources = []
        for doc, _score in results:
            source = doc.metadata.get("source", "unknown")
            if source not in sources:
                sources.append(source)

        return response.content, sources

    def reset(self) -> None:
        """Clear short-term conversation memory (the vector store is untouched)."""
        self.memory.clear()
