"""Unit tests for `src.retriever.Retriever`.

Verifies `format_context` tags sources correctly and `search` respects
`top_k`, using a fake vector store instead of a real Chroma instance.

Imports: `src.retriever.Retriever`, `langchain_core.documents.Document`.
"""

from __future__ import annotations

from langchain_core.documents import Document

from src.retriever import Retriever


class _FakeVectorStore:
    """Minimal stand-in for Chroma exposing similarity_search_with_score."""

    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self._results = results

    def similarity_search_with_score(self, query: str, k: int):
        return self._results[:k]


def test_search_respects_top_k() -> None:
    """search() should only return up to `top_k` results."""
    results = [
        (Document(page_content=f"fact {i}", metadata={"source": f"f{i}.md"}), 0.1 * i)
        for i in range(5)
    ]
    retriever = Retriever(_FakeVectorStore(results), top_k=2)

    found = retriever.search("anything")

    assert len(found) == 2


def test_format_context_tags_sources() -> None:
    """format_context() should tag each chunk with its source file."""
    results = [
        (Document(page_content="I like cycling.", metadata={"source": "about_me.md"}), 0.1),
        (Document(page_content="I live in Berlin.", metadata={"source": "profile.md"}), 0.2),
    ]
    retriever = Retriever(_FakeVectorStore(results), top_k=2)

    context = retriever.format_context(results)

    assert "[source: about_me.md]" in context
    assert "[source: profile.md]" in context
    assert "\n---\n" in context
