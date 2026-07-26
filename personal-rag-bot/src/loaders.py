"""[RAG build] Document loading.

Defines `load_documents(raw_dir)`, which reads every `.txt`/`.md` file under
`data/raw/` into a `list[Document]` for downstream chunking.

Imports: `pathlib.Path`, `langchain_community.document_loaders.TextLoader`,
`langchain_core.documents.Document`.
Imported by: `src/chunker.py` callers, `scripts/ingest.py`.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

_VALID_SUFFIXES = {".txt", ".md"}


def load_documents(raw_dir: Path) -> list[Document]:
    """Load every text/markdown file in a directory into Documents.

    Each document's metadata gets a "source" key set to the file name.

    Args:
        raw_dir: Directory containing personal knowledge files.

    Returns:
        A list of loaded `Document` objects.

    Raises:
        RuntimeError: if the directory contains no `.txt`/`.md` files.
    """
    paths = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix in _VALID_SUFFIXES
    )
    if not paths:
        raise RuntimeError(f"No .txt/.md files found under {raw_dir}.")

    documents: list[Document] = []
    for path in paths:
        loaded = TextLoader(str(path), encoding="utf-8").load()
        for doc in loaded:
            doc.metadata["source"] = path.name
        documents.extend(loaded)
    return documents
