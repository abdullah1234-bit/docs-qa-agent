"""BM25 keyword search: offline, no models needed."""
from docs_qa.bm25 import BM25, tokenize


def test_tokenize_keeps_codes_and_splits_parts():
    toks = tokenize("Error E-442: the firmware failed. Fridays are under-fermented!")
    assert "e-442" in toks and "442" in toks          # code kept whole and split
    assert "friday" in toks                           # tiny stemmer: fridays -> friday
    assert "under-fermented" in toks and "fermented" in toks
    assert "the" not in toks                          # stopword dropped


def test_exact_code_wins():
    docs = [
        "E-101: the WAN cable is unplugged.",
        "E-442: a firmware update failed checksum verification.",
        "The router has a 3-year warranty.",
    ]
    top = BM25(docs).top("what does E-442 mean", k=3)
    assert top[0][0] == 1


def test_rare_words_count_more():
    docs = ["router router router setup", "router checksum", "router guide"]
    scores = BM25(docs).scores("router checksum")
    assert scores[1] == max(scores)


def test_no_match_returns_nothing():
    assert BM25(["sourdough starter"]).top("firmware", k=5) == []
