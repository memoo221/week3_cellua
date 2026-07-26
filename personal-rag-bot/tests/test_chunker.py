"""Unit tests for `src.chunker.split_documents`.

Verifies chunking produces the expected number of chunks and preserves
overlap/metadata behavior, without touching any external services.

Imports: `src.chunker`, `langchain_core.documents.Document`.
"""

from __future__ import annotations

from langchain_core.documents import Document

from src.chunker import split_documents


def test_split_documents_preserves_metadata() -> None:
    """Every chunk should inherit its source document's metadata."""
    doc = Document(
        page_content=" ".join(f"word{i}" for i in range(200)),
        metadata={"source": "about_me.md"},
    )

    chunks = split_documents([doc], chunk_size=50, chunk_overlap=10)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "about_me.md"


def test_split_documents_respects_overlap() -> None:
    """Larger overlap should produce more (or equal) chunks for the same text."""
    doc = Document(
        page_content=" ".join(f"word{i}" for i in range(200)),
        metadata={"source": "about_me.md"},
    )

    low_overlap = split_documents([doc], chunk_size=50, chunk_overlap=0)
    high_overlap = split_documents([doc], chunk_size=50, chunk_overlap=25)

    assert len(high_overlap) >= len(low_overlap)
