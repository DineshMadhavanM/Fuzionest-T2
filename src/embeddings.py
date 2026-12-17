"""
Embedding Generation Module (embeddings.py)

What are Embeddings?
--------------------
Embeddings are dense numerical vector representations (lists of floating-point
numbers) of text. Instead of matching exact keywords, an embedding model maps
sentences and paragraphs into a multi-dimensional semantic space where texts
with similar meanings lie close together.

Why are Embeddings Necessary in RAG?
------------------------------------
Users often phrase questions differently from the exact wording in an HR policy
document (for example, asking "How many sick days do I get?" when the policy
says "Medical Leave entitlement"). By converting both the document chunks and
the user's question into vectors using the SAME embedding model
(sentence-transformers/all-MiniLM-L6-v2), we can use vector similarity search
in ChromaDB to retrieve the most relevant policy passages by meaning.
"""

from __future__ import annotations

from typing import List

from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    """Wrapper around SentenceTransformer for consistent indexing and query embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        try:
            # Load the local Sentence Transformers model (no external paid API used)
            self.model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}': {exc}"
            ) from exc

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Convert a list of document chunk strings into numerical vector embeddings.
        Used during document indexing into ChromaDB.
        """
        if not texts:
            return []
        vectors = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Convert a single user question into a numerical vector embedding using
        the exact same model used for document indexing.
        """
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty when generating embeddings.")
        vector = self.model.encode(query, convert_to_numpy=True, show_progress_bar=False)
        return vector.tolist()
