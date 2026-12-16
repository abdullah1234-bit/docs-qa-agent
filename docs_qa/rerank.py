"""Re-ranking: a second, more careful pass over the best search candidates.

The embedding model in embeddings.py encodes the query and each chunk
*separately* into vectors. That is fast (chunk vectors are computed once, at
ingest) but coarse: the model never sees the question and the chunk together.

A cross-encoder reads the query and one chunk *together* and outputs a single
relevance score. That is much more accurate, but too slow to run on every
chunk in a big collection. So we combine them:

    hybrid search -> best ~20 candidates -> cross-encoder re-scores them -> keep top 5

The model (ms-marco-MiniLM-L-6-v2, about 80 MB, runs on CPU via ONNX) is
downloaded on first use. If it can't be loaded (for example, offline), search
falls back to the hybrid ranking and says so once.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# Keep the downloaded model next to Chroma's (~/.cache), not in a temp folder.
CACHE_DIR = os.getenv("FASTEMBED_CACHE_PATH") or str(Path.home() / ".cache" / "fastembed")


@lru_cache(maxsize=1)
def _model():
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        return TextCrossEncoder(RERANK_MODEL, cache_dir=CACHE_DIR)
    except Exception as e:  # missing package, no network, ...
        print(f"[rerank] could not load {RERANK_MODEL} ({type(e).__name__}: {str(e)[:120]}); "
              "using hybrid ranking without re-ranking.", file=sys.stderr)
        return None


def available() -> bool:
    return _model() is not None


def rerank_scores(query: str, texts: list[str]) -> list[float] | None:
    """One relevance score per text (higher is better), or None if no model is available."""
    model = _model()
    if model is None or not texts:
        return None
    return [float(s) for s in model.rerank(query, texts)]
