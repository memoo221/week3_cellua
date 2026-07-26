"""[RAG both] Embedding model construction.

Defines `get_embeddings(settings)`, an `lru_cache`-wrapped factory returning
a `HuggingFaceEmbeddings` instance using a sentence-transformers MiniLM
model, per `Settings.embedding_model`.

This exact model/instance is reused by both the ingest pipeline and the
query-time retriever: embedding queries with a different model than the one
used to build the Chroma collection silently invalidates similarity search
(the vectors would no longer live in the same space), so never change
`EMBEDDING_MODEL` without re-running `scripts/ingest.py --rebuild`.

Imports: `functools.lru_cache`,
`langchain_huggingface.HuggingFaceEmbeddings`,
`config.settings.Settings`.
Imported by: `src/vectorstore.py`, `src/retriever.py`, `scripts/ingest.py`.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import Settings


@lru_cache(maxsize=1)
def get_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """Build (and cache) the sentence-transformers embedding model.

    Args:
        settings: Application settings holding the embedding model name.

    Returns:
        A `HuggingFaceEmbeddings` instance, loaded once per process.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
