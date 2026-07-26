"""[RAG build] Document chunking.

Defines `split_documents(docs, chunk_size, chunk_overlap)`, which splits
loaded `Document` objects into overlapping token-based chunks using
`TokenTextSplitter`, preserving source metadata on each chunk.

Imports: `langchain_classic.text_splitter.TokenTextSplitter`,
`langchain_core.documents.Document`.
Imported by: `scripts/ingest.py`.
"""

from __future__ import annotations

from langchain_classic.text_splitter import TokenTextSplitter
from langchain_core.documents import Document


def split_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Split documents into overlapping token-based chunks.

    Args:
        docs: Source documents to split.
        chunk_size: Target chunk size, in tokens.
        chunk_overlap: Number of overlapping tokens between consecutive chunks.

    Returns:
        A list of chunked `Document` objects, each inheriting its source
        document's metadata.
    """
    splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)
