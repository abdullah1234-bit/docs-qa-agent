"""Step 4 of RAG: store vectors and find the most relevant chunks for a query.

Chroma is a vector database that runs inside your Python process and saves
to a folder (.chroma/). We compute embeddings ourselves (embeddings.py) and
hand Chroma the raw vectors, so nothing is hidden.

Search can run in four modes (config.RETRIEVAL_MODE):

  vector         nearest neighbours by embedding (good at meaning and paraphrase)
  bm25           keyword scoring (good at exact codes, names, rare words), see bm25.py
  hybrid         both lists merged with Reciprocal Rank Fusion (RRF)
  hybrid_rerank  hybrid candidates re-scored by a cross-encoder, see rerank.py

Reciprocal Rank Fusion: a chunk's fused score is the sum over the lists it
appears in of 1 / (RRF_K + rank). It only uses ranks, not raw scores, so it
can merge a cosine similarity (0..1) with a BM25 score (0..anything) without
any tuning. Chunks that both retrievers like float to the top.
"""
from __future__ import annotations

from dataclasses import dataclass

import chromadb

from . import rerank
from .bm25 import BM25
from .chunking import Chunk
from .config import CANDIDATES, COLLECTION, DB_PATH, RETRIEVAL_MODE, RETRIEVAL_MODES, RRF_K, TOP_K
from .embeddings import EMBEDDING_MODEL, embed


@dataclass
class Hit:
    source: str
    page: int
    text: str
    score: float  # higher is better; the scale depends on the mode (cosine, BM25, RRF or cross-encoder)
    id: str = ""


def rrf_fuse(rankings: list[list[Hit]], k: int = RRF_K) -> list[Hit]:
    """Merge several ranked lists into one with Reciprocal Rank Fusion."""
    fused: dict[str, Hit] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = hit.id or f"{hit.source}|{hit.page}|{hit.text}"
            fused.setdefault(key, hit)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    order = sorted(scores, key=scores.get, reverse=True)
    return [Hit(fused[key].source, fused[key].page, fused[key].text, scores[key], fused[key].id) for key in order]


class VectorStore:
    def __init__(self, path: str = DB_PATH, mode: str = RETRIEVAL_MODE):
        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(
            COLLECTION,
            embedding_function=None,  # we pass vectors in ourselves
            metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
        )
        self.mode = mode
        self._bm25: tuple[BM25, list[Hit]] | None = None  # built lazily, reset when chunks change

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode {value!r}; use one of {RETRIEVAL_MODES}")
        self._mode = value

    # ---------------------------------------------------------------- writing
    def add(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.col.upsert(
                ids=[c.id for c in batch],
                embeddings=embed([c.text for c in batch]),
                documents=[c.text for c in batch],
                metadatas=[{"source": c.source, "page": c.page, "index": c.index} for c in batch],
            )
        self._bm25 = None

    def delete_source(self, source: str) -> None:
        self.col.delete(where={"source": source})
        self._bm25 = None

    # ---------------------------------------------------------------- reading
    def vector_search(self, query: str, k: int) -> list[Hit]:
        if self.col.count() == 0:
            return []
        res = self.col.query(query_embeddings=embed([query]), n_results=min(k, self.col.count()))
        return [
            Hit(meta["source"], int(meta["page"]), doc, 1.0 - dist, cid)
            for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def keyword_search(self, query: str, k: int) -> list[Hit]:
        if self._bm25 is None:
            data = self.col.get(include=["documents", "metadatas"])
            chunks = [Hit(m["source"], int(m["page"]), d, 0.0, cid)
                      for cid, d, m in zip(data["ids"], data["documents"], data["metadatas"])]
            self._bm25 = (BM25([c.text for c in chunks]), chunks)
        index, chunks = self._bm25
        if not chunks:
            return []
        return [Hit(chunks[i].source, chunks[i].page, chunks[i].text, s, chunks[i].id) for i, s in index.top(query, k)]

    def search(self, query: str, k: int = TOP_K, mode: str | None = None) -> list[Hit]:
        mode = mode or self.mode
        if mode == "vector":
            return self.vector_search(query, k)
        if mode == "bm25":
            return self.keyword_search(query, k)

        fused = rrf_fuse([self.vector_search(query, CANDIDATES), self.keyword_search(query, CANDIDATES)])
        if mode == "hybrid_rerank":
            candidates = fused[:CANDIDATES]
            scores = rerank.rerank_scores(query, [h.text for h in candidates])
            if scores is not None:
                ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
                return [Hit(h.source, h.page, h.text, s, h.id) for h, s in ranked[:k]]
        return fused[:k]

    def sources(self) -> dict[str, int]:
        """Return {file name: number of chunks}."""
        counts: dict[str, int] = {}
        for meta in self.col.get(include=["metadatas"])["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return dict(sorted(counts.items()))

    def count(self) -> int:
        return self.col.count()
