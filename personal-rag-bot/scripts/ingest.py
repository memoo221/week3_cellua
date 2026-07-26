"""CLI: build the Chroma index from `data/raw/`.

Loads documents (`src.loaders.load_documents`), chunks them
(`src.chunker.split_documents`), embeds them (`src.embedder.get_embeddings`),
and writes them into Chroma (`src.vectorstore.build_vectorstore`), which
auto-persists to `data/chroma/`. Supports a `--rebuild` flag that deletes
`data/chroma/` before re-ingesting.

Imports: `argparse`, `shutil`, `src.loaders`, `src.chunker`, `src.embedder`,
`src.vectorstore`, `src.utils.logger.get_logger`, `config.settings.Settings`.
Run as: `python scripts/ingest.py [--rebuild]`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from src.chunker import split_documents
from src.embedder import get_embeddings
from src.loaders import load_documents
from src.utils.logger import get_logger
from src.vectorstore import build_vectorstore

logger = get_logger(__name__)


def main() -> None:
    """Run the ingest pipeline: load, chunk, embed, and index."""
    parser = argparse.ArgumentParser(description="Build the Chroma index from data/raw/.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete the existing Chroma persist directory before ingesting.",
    )
    args = parser.parse_args()

    settings = get_settings()

    if args.rebuild and settings.chroma_persist_dir.exists():
        shutil.rmtree(settings.chroma_persist_dir)
        logger.info("Deleted existing Chroma store at %s", settings.chroma_persist_dir)

    documents = load_documents(settings.raw_data_dir)
    logger.info("Loaded %d document(s) from %s", len(documents), settings.raw_data_dir)

    chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)
    logger.info("Split into %d chunk(s)", len(chunks))

    embeddings = get_embeddings(settings)
    build_vectorstore(chunks, embeddings, settings)
    logger.info("Persisted Chroma collection to %s", settings.chroma_persist_dir)


if __name__ == "__main__":
    main()
