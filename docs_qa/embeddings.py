"""Step 3 of RAG: turn text into vectors (lists of numbers).

Texts with similar meaning get vectors that point in similar directions, so
"How many vacation days do I get?" lands near "Employees receive 25 days of
paid leave" even though they share almost no words.

We use all-MiniLM-L6-v2, a small open model that runs locally on your CPU
(the first run downloads ~80 MB). It is free and private. Claude itself does
not produce embeddings; for higher quality you can swap in a hosted
embeddings API here (Anthropic's docs point to Voyage AI). Only this file
needs to change, but you must re-ingest because vectors from different
models are not comparable.
"""
from functools import lru_cache

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _model():
    return ONNXMiniLM_L6_V2()


def embed(texts: list[str]) -> list[list[float]]:
    return [list(map(float, v)) for v in _model()(texts)]
