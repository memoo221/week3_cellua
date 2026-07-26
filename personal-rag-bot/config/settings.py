"""Infrastructure configuration only - no personal content.

Loads environment variables from `.env` via `python-dotenv` and exposes them
as a `Settings` dataclass: OpenRouter credentials/model, embedding model,
chunking/retrieval parameters, memory window, and filesystem paths
(RAW_DATA_DIR, CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME, PROFILE_PATH).
Exposes `get_settings()`, an `lru_cache`-wrapped singleton accessor.

Imports: `os`, `functools.lru_cache`, `dataclasses.dataclass`,
`dotenv.load_dotenv`.
Imported by: `src/llm.py`, `src/embedder.py`, `src/profile.py`,
`src/loaders.py`, `src/chunker.py`, `src/vectorstore.py`, `src/retriever.py`,
`src/memory.py`, `scripts/ingest.py`, `scripts/chat.py`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Infrastructure configuration for the personal-rag-bot pipeline."""

    openrouter_api_key: str
    model_name: str
    temperature: float
    chunk_size: int
    chunk_overlap: int
    top_k: int
    memory_window: int
    raw_data_dir: Path
    chroma_persist_dir: Path
    chroma_collection_name: str
    profile_path: Path
    base_url: str = "https://openrouter.ai/api/v1"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load `.env` and build the cached `Settings` singleton.

    Returns:
        The process-wide `Settings` instance.

    Raises:
        RuntimeError: if `OPENROUTER_API_KEY` is not set.
    """
    load_dotenv()

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in."
        )

    return Settings(
        openrouter_api_key=api_key,
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        model_name=os.getenv("MODEL_NAME", "openai/gpt-4o-mini"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        temperature=float(os.getenv("TEMPERATURE", "0.2")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
        top_k=int(os.getenv("TOP_K", "4")),
        memory_window=int(os.getenv("MEMORY_WINDOW", "10")),
        raw_data_dir=Path(os.getenv("RAW_DATA_DIR", "data/raw")),
        chroma_persist_dir=Path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma")),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "personal_facts"),
        profile_path=Path(os.getenv("PROFILE_PATH", "data/profile.yaml")),
    )
