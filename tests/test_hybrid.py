"""Hybrid search (vector + BM25, fused with RRF) and the re-rank step.

Runs offline: the embedding model is replaced by a tiny fake, and the
cross-encoder by a function that prefers chunks containing a given word.
"""
import zlib

import pytest

import docs_qa.store as store_mod
from docs_qa.chunking import Chunk
from docs_qa.store import Hit, VectorStore, rrf_fuse


def fake_embed(texts):
    """Bag-of-letters vectors: crude, but deterministic and dependency-free."""
    out = []
    for t in texts:
        v = [0.0] * 32
        for w in t.lower().split():
            v[zlib.crc32(w.encode()) % 32] += 1.0
        out.append(v if any(v) else [1.0] + [0.0] * 31)
    return out


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod, "embed", fake_embed)
    s = VectorStore(path=str(tmp_path / "db"), mode="hybrid")
    texts = [
        "E-442: a firmware update failed checksum verification.",
        "Hold the reset button for 12 seconds to erase all settings.",
        "Full-time employees receive 25 days of paid annual leave.",
        "The guest network is isolated from your main network.",
    ]
    s.add([Chunk(f"c{i}", "doc.md", 1, i, t) for i, t in enumerate(texts)])
    return s


def test_rrf_prefers_chunks_both_lists_agree_on():
    a, b, c = (Hit("f", 1, t, 0.0, t) for t in "abc")
    fused = rrf_fuse([[a, b, c], [b, c, a]])
    assert fused[0].id == "b"                    # ranks 2 and 1 beat ranks 1 and 3
    assert {h.id for h in fused} == {"a", "b", "c"}


def test_every_mode_returns_k_hits(store):
    for mode in ("vector", "bm25", "hybrid"):
        hits = store.search("E-442 checksum", k=2, mode=mode)
        assert 1 <= len(hits) <= 2


def test_hybrid_finds_exact_code(store):
    assert "E-442" in store.search("what is E-442", k=1, mode="hybrid")[0].text


def test_rerank_reorders_candidates(store, monkeypatch):
    def fake_rerank(query, texts):
        return [1.0 if "guest" in t else 0.0 for t in texts]
    monkeypatch.setattr(store_mod.rerank, "rerank_scores", fake_rerank)
    hits = store.search("network firmware reset leave", k=2, mode="hybrid_rerank")
    assert "guest" in hits[0].text


def test_rerank_falls_back_to_hybrid_without_model(store, monkeypatch):
    monkeypatch.setattr(store_mod.rerank, "rerank_scores", lambda q, t: None)
    q = "firmware checksum"
    assert [h.id for h in store.search(q, k=3, mode="hybrid_rerank")] == [h.id for h in store.search(q, k=3, mode="hybrid")]


def test_bm25_index_refreshes_after_add(store):
    assert store.search("sourdough", k=1, mode="bm25") == []
    store.add([Chunk("new", "bread.md", 1, 0, "Feed the sourdough starter daily.")])
    assert store.search("sourdough", k=1, mode="bm25")[0].source == "bread.md"


def test_unknown_mode_rejected(store):
    with pytest.raises(ValueError):
        store.mode = "magic"
