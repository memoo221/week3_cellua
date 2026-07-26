"""Unit tests for `src.chatbot.PersonalChatbot`.

Verifies that `ask()` calls the retriever, then the LLM, then records to
memory, in that order, and that the identity profile is loaded exactly once
at construction time rather than on every call. All external dependencies
(LLM, embeddings, vector store, profile file) are mocked.

Imports: `unittest.mock`, `src.chatbot.PersonalChatbot`,
`config.settings.Settings`.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from config.settings import Settings


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        openrouter_api_key="test-key",
        model_name="openai/gpt-4o-mini",
        temperature=0.2,
        chunk_size=500,
        chunk_overlap=50,
        top_k=4,
        memory_window=10,
        raw_data_dir=tmp_path / "raw",
        chroma_persist_dir=tmp_path / "chroma",
        chroma_collection_name="test_collection",
        profile_path=tmp_path / "profile.yaml",
    )


def test_ask_calls_retriever_then_llm_then_memory(tmp_path: Path) -> None:
    """ask() should search -> format context -> invoke the LLM -> update memory."""
    settings = _make_settings(tmp_path)
    call_order: list[str] = []

    fake_response = MagicMock()
    fake_response.content = "Hello there."

    with patch("src.chatbot.load_profile", return_value={"name": "Jane"}), \
        patch("src.chatbot.render_profile", return_value="name: Jane"), \
        patch("src.chatbot.build_llm") as mock_build_llm, \
        patch("src.chatbot.get_embeddings", return_value=MagicMock()), \
        patch("src.chatbot.vectorstore_exists", return_value=True), \
        patch("src.chatbot.load_vectorstore", return_value=MagicMock()), \
        patch("src.chatbot.Retriever") as mock_retriever_cls, \
        patch("src.chatbot.ChatMemory") as mock_memory_cls:

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = lambda *a, **k: (
            call_order.append("llm.invoke") or fake_response
        )
        mock_build_llm.return_value = mock_llm

        mock_retriever = MagicMock()
        mock_retriever.search.side_effect = lambda *a, **k: (
            call_order.append("retriever.search") or []
        )
        mock_retriever.format_context.side_effect = lambda *a, **k: (
            call_order.append("retriever.format_context") or ""
        )
        mock_retriever_cls.return_value = mock_retriever

        mock_memory = MagicMock()
        mock_memory.as_text.return_value = ""
        mock_memory.add_user.side_effect = lambda *a, **k: call_order.append(
            "memory.add_user"
        )
        mock_memory.add_ai.side_effect = lambda *a, **k: call_order.append(
            "memory.add_ai"
        )
        mock_memory_cls.return_value = mock_memory

        from src.chatbot import PersonalChatbot

        bot = PersonalChatbot(settings)
        answer = bot.ask("What do I do for work?")

    assert answer == "Hello there."
    assert call_order == [
        "retriever.search",
        "retriever.format_context",
        "llm.invoke",
        "memory.add_user",
        "memory.add_ai",
    ]


def test_profile_loaded_once_not_per_call(tmp_path: Path) -> None:
    """load_profile() should be called during __init__, never again in ask()."""
    settings = _make_settings(tmp_path)

    fake_response = MagicMock()
    fake_response.content = "Sure."

    with patch("src.chatbot.load_profile", return_value={"name": "Jane"}) as mock_load, \
        patch("src.chatbot.render_profile", return_value="name: Jane"), \
        patch("src.chatbot.build_llm") as mock_build_llm, \
        patch("src.chatbot.get_embeddings", return_value=MagicMock()), \
        patch("src.chatbot.vectorstore_exists", return_value=True), \
        patch("src.chatbot.load_vectorstore", return_value=MagicMock()), \
        patch("src.chatbot.Retriever") as mock_retriever_cls, \
        patch("src.chatbot.ChatMemory") as mock_memory_cls:

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = fake_response
        mock_build_llm.return_value = mock_llm

        mock_retriever = MagicMock()
        mock_retriever.search.return_value = []
        mock_retriever.format_context.return_value = ""
        mock_retriever_cls.return_value = mock_retriever

        mock_memory = MagicMock()
        mock_memory.as_text.return_value = ""
        mock_memory_cls.return_value = mock_memory

        from src.chatbot import PersonalChatbot

        bot = PersonalChatbot(settings)
        assert mock_load.call_count == 1

        bot.ask("Question one?")
        bot.ask("Question two?")

        assert mock_load.call_count == 1


def test_missing_vectorstore_raises(tmp_path: Path) -> None:
    """Constructing PersonalChatbot without a built index should fail clearly."""
    settings = _make_settings(tmp_path)

    with patch("src.chatbot.load_profile", return_value={"name": "Jane"}), \
        patch("src.chatbot.render_profile", return_value="name: Jane"), \
        patch("src.chatbot.build_llm", return_value=MagicMock()), \
        patch("src.chatbot.get_embeddings", return_value=MagicMock()), \
        patch("src.chatbot.vectorstore_exists", return_value=False):

        from src.chatbot import PersonalChatbot

        try:
            PersonalChatbot(settings)
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "ingest.py" in str(exc)
