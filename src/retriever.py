"""
Vector Database & Semantic Retrieval Module (retriever.py)

Manages persistent local storage in ChromaDB inside the `chroma_db/` directory,
indexes document chunks without creating duplicates on restart, and retrieves
the top 3 most semantically relevant chunks for any user question.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import chromadb

from src.embeddings import EmbeddingModel
from src.ingestion import DocumentChunk


@dataclass
class RetrievedChunk:
    """Represents a retrieved chunk along with its citation metadata."""

    chunk_id: str
    document_name: str
    page_number: int
    section_name: str
    text: str
    distance: float


class PolicyRetriever:
    """Handles ChromaDB persistence, indexing, and top-k semantic retrieval."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        persist_directory: str = "chroma_db",
        collection_name: str = "hr_leave_policy",
    ) -> None:
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        os.makedirs(self.persist_directory, exist_ok=True)

        try:
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize ChromaDB at '{self.persist_directory}': {exc}"
            ) from exc

    def index_chunks(self, chunks: List[DocumentChunk]) -> int:
        """
        Store document chunks, their embeddings, and metadata in ChromaDB.
        Skips chunks whose IDs already exist so restarts do not create duplicates.

        Returns:
            Number of newly inserted chunks.
        """
        if not chunks:
            return 0

        try:
            existing = self.collection.get(include=[])
            existing_ids = set(existing.get("ids", []))
        except Exception as exc:
            raise RuntimeError(f"Failed to query existing ChromaDB records: {exc}") from exc

        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        ids = [c.chunk_id for c in new_chunks]
        metadatas = [
            {
                "document_name": c.document_name,
                "page_number": c.page_number,
                "section_name": c.section_name,
            }
            for c in new_chunks
        ]

        embeddings = self.embedding_model.embed_texts(texts)

        try:
            self.collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to insert chunks into ChromaDB: {exc}") from exc

        return len(new_chunks)

    def retrieve(self, question: str, top_k: int = 3) -> List[RetrievedChunk]:
        """
        Convert the user question into an embedding and retrieve the top `top_k`
        (default 3) most semantically similar chunks from ChromaDB.
        """
        try:
            total_stored = self.collection.count()
        except Exception as exc:
            raise RuntimeError(f"Failed to read ChromaDB collection count: {exc}") from exc

        if total_stored == 0:
            return []

        n_results = min(top_k, total_stored)
        query_embedding = self.embedding_model.embed_query(question)

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RuntimeError(f"ChromaDB semantic search failed: {exc}") from exc

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: List[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            doc_text = documents[idx] if idx < len(documents) else ""
            dist = float(distances[idx]) if idx < len(distances) else 0.0

            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_name=str(meta.get("document_name", "Unknown")),
                    page_number=int(meta.get("page_number", 0)),
                    section_name=str(meta.get("section_name", "General")),
                    text=doc_text,
                    distance=dist,
                )
            )

        return retrieved
