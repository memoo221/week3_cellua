"""[RAG query] Long-term memory retrieval.

Defines `Retriever`, a thin wrapper around a loaded Chroma store that runs
top-k similarity search and formats the results into a context string for
prompting.

Imports: `langchain_chroma.Chroma`, `langchain_core.documents.Document`.
Imported by: `src/chatbot.py`.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document


class Retriever:
    """Retrieves and formats long-term memory context from Chroma."""

    def __init__(self, vectorstore: Chroma, top_k: int) -> None:
        """Store the vector store and retrieval width.

        Args:
            vectorstore: A loaded Chroma vector store.
            top_k: Number of chunks to retrieve per query.
        """
        self.vectorstore = vectorstore
        self.top_k = top_k

    def search(self, query: str) -> list[tuple[Document, float]]:
        """Run similarity search against the vector store.

        Args:
            query: The user's question.

        Returns:
            A list of (Document, distance_score) tuples, most similar first.
        """
        return self.vectorstore.similarity_search_with_score(query, k=self.top_k)

    def format_context(self, results: list[tuple[Document, float]]) -> str:
        """Join retrieved chunks into a single context string.

        Each chunk is tagged with its source file and separated by "---".

        Args:
            results: Output of `search()`.

        Returns:
            A formatted context string, or an empty string if no results.
        """
        blocks = [
            f"{doc.page_content}\n[source: {doc.metadata.get('source', 'unknown')}]"
            for doc, _score in results
        ]
        return "\n---\n".join(blocks)
