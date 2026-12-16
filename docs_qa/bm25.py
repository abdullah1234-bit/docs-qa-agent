"""Keyword search with BM25, written out by hand so you can see how it works.

Vector search matches meaning: "time off" finds "annual leave". It is weak at
exact tokens it has never seen used in context, such as error codes ("E-442"),
product names or IDs. Keyword search is the opposite: it finds "E-442"
instantly but misses paraphrases. Hybrid search runs both and merges them.

BM25 scores a chunk for a query by adding up, for each query word:

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))

- idf: rare words count more than common ones ("checksum" beats "the").
- tf: how often the word appears in this chunk, with diminishing returns (k1).
- len / avg_len: long chunks are penalised a little, so they don't win just
  by containing more words (b controls how much).
"""
from __future__ import annotations

import math
import re
from collections import Counter

# Words like "E-442" or "gemini-3.5" stay whole, so codes match exactly.
TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its my of on or so that the "
    "their there this to was what when where which who why will with you your".split()
)


def _stem(tok: str) -> str:
    """A deliberately tiny stemmer: "fridays" -> "friday", "days" -> "day"."""
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") and not tok[-2].isdigit():
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tok = _stem(tok)
        tokens.append(tok)
        # Also index the parts of a compound token, so "E-442" matches "442"
        # and "under-fermented" matches "fermented".
        if "-" in tok:
            tokens.extend(_stem(p) for p in tok.split("-") if p and p not in STOPWORDS)
    return tokens


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        # The "+1" inside the log keeps idf positive even for very common words.
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lens):
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (document index, score) for the k best matches with a score above 0."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:k] if s > 0]
