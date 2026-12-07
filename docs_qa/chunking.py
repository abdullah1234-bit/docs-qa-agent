"""Step 2 of RAG: split pages into chunks small enough to embed and retrieve.

Why chunk at all? An embedding is one vector per piece of text. A whole
50-page PDF squeezed into one vector loses detail, so search gets fuzzy.
Small chunks give precise matches; overlap stops a sentence that straddles
a boundary from being lost.

The splitter tries to break on the "nicest" boundary first: blank lines
(paragraphs), then newlines, then sentence ends, then spaces.
"""
import hashlib
from dataclasses import dataclass

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .loaders import Page

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: str
    source: str
    page: int
    index: int     # position of this chunk within its page
    text: str


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Look backwards from the hard limit for a natural break point,
            # but not so far back that the chunk becomes tiny.
            window = text[start:end]
            for sep in SEPARATORS:
                cut = window.rfind(sep)
                if cut > size * 0.5:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # step back for overlap, always advance
    return chunks


def chunk_pages(pages: list[Page]) -> list[Chunk]:
    out = []
    for page in pages:
        for i, piece in enumerate(split_text(page.text)):
            # A stable id means re-ingesting the same file replaces, not duplicates.
            digest = hashlib.sha1(f"{page.source}|{page.page}|{i}|{piece}".encode()).hexdigest()[:16]
            out.append(Chunk(digest, page.source, page.page, i, piece))
    return out
