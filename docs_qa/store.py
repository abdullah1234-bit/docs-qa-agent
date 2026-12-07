"""Step 4 of RAG: store vectors and find the nearest ones to a query.

Chroma is a vector database that runs inside your Python process and saves
to a folder (.chroma/). We compute embeddings ourselves (embeddings.py) and
hand Chroma the raw vectors, so nothing is hidden.
"""
from dataclasses import dataclass

import chromadb

from .chunking import Chunk
from .config import COLLECTION, DB_PATH, TOP_K
from .embeddings import EMBEDDING_MODEL, embed


@dataclass
class Hit:
    source: str
    page: int
    text: str
    score: float  # cosine similarity, 1.0 = identical meaning


class VectorStore:
    def __init__(self, path: str = DB_PATH):
        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(
            COLLECTION,
            embedding_function=None,  # we pass vectors in ourselves
            metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
        )

    def add(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.col.upsert(
                ids=[c.id for c in batch],
                embeddings=embed([c.text for c in batch]),
                documents=[c.text for c in batch],
                metadatas=[{"source": c.source, "page": c.page, "index": c.index} for c in batch],
            )

    def delete_source(self, source: str) -> None:
        self.col.delete(where={"source": source})

    def search(self, query: str, k: int = TOP_K) -> list[Hit]:
        if self.col.count() == 0:
            return []
        res = self.col.query(query_embeddings=embed([query]), n_results=min(k, self.col.count()))
        return [
            Hit(meta["source"], int(meta["page"]), doc, 1.0 - dist)
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def sources(self) -> dict[str, int]:
        """Return {file name: number of chunks}."""
        counts: dict[str, int] = {}
        for meta in self.col.get(include=["metadatas"])["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return dict(sorted(counts.items()))

    def count(self) -> int:
        return self.col.count()
