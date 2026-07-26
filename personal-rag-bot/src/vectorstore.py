"""[RAG build/query] Chroma vector store wrapper.

Defines `build_vectorstore()` to create a persisted Chroma collection from
chunks, `load_vectorstore()` to reopen an existing collection, and
`vectorstore_exists()` to check whether a collection has already been
built. Chroma auto-persists on write, so no explicit save() call is needed.

Imports: `langchain_chroma.Chroma`, `langchain_core.documents.Document`,
`langchain_core.embeddings.Embeddings`, `config.settings.Settings`.
Imported by: `src/retriever.py`, `scripts/ingest.py`.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config.settings import Settings


def build_vectorstore(
    chunks: list[Document], embeddings: Embeddings, settings: Settings
) -> Chroma:
    """Create a persisted Chroma collection from document chunks.

    Args:
        chunks: Chunked documents to embed and index.
        embeddings: The embedding model to use.
        settings: Application settings holding the persist directory and
            collection name.

    Returns:
        The populated `Chroma` vector store (already persisted to disk).
    """
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(settings.chroma_persist_dir),
        collection_name=settings.chroma_collection_name,
    )


def load_vectorstore(embeddings: Embeddings, settings: Settings) -> Chroma:
    """Reopen an existing persisted Chroma collection.

    Args:
        embeddings: The embedding model matching the one used at build time.
        settings: Application settings holding the persist directory and
            collection name.

    Returns:
        The reopened `Chroma` vector store.
    """
    return Chroma(
        persist_directory=str(settings.chroma_persist_dir),
        embedding_function=embeddings,
        collection_name=settings.chroma_collection_name,
    )


def vectorstore_exists(settings: Settings) -> bool:
    """Check whether a Chroma collection has already been built.

    Args:
        settings: Application settings holding the persist directory.

    Returns:
        True if the persist directory exists and contains data.
    """
    persist_dir = settings.chroma_persist_dir
    if not persist_dir.exists():
        return False
    return any(p.name != ".gitkeep" for p in persist_dir.iterdir())
