from docs_qa.chunking import chunk_pages, split_text
from docs_qa.loaders import Page


def test_short_text_is_one_chunk():
    assert split_text("hello world", size=100) == ["hello world"]


def test_long_text_is_split_with_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # neighbouring chunks share some text because of the overlap
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_prefers_paragraph_breaks():
    text = ("a" * 150) + "\n\n" + ("b" * 150)
    assert split_text(text, size=200, overlap=0) == ["a" * 150, "b" * 150]


def test_chunk_ids_are_stable():
    pages = [Page("x.md", 1, "some text " * 200)]
    assert [c.id for c in chunk_pages(pages)] == [c.id for c in chunk_pages(pages)]
