"""Offline test for the Gemini agent's prompt-based citations (no API key needed)."""
from docs_qa.agent_gemini import GeminiAgent
from docs_qa.store import Hit


class FakeStore:
    def search(self, query, k=5):
        return []


def test_labels_become_numbered_citations():
    agent = GeminiAgent(store=FakeStore(), client=object())
    a = agent._label(Hit("handbook.md", 1, "25 days of leave", 0.9))
    b = agent._label(Hit("handbook.md", 1, "carry over 5 days", 0.8))   # same page, different chunk
    c = agent._label(Hit("notes.pdf", 3, "rye flour", 0.7))
    assert (a, b, c) == ("S1", "S2", "S3")
    text, cits = agent.render_with_citations(f"Leave is 25 days [{a}][{b}]. Feed with rye [{c}]. Fake [S99].")
    assert text == "Leave is 25 days [1]. Feed with rye [2]. Fake ."
    assert [c.title for c in cits] == ["handbook.md (p.1)", "notes.pdf (p.3)"]
    assert cits[0].quotes == ["25 days of leave", "carry over 5 days"]


def test_comma_separated_labels():
    agent = GeminiAgent(store=FakeStore(), client=object())
    agent._label(Hit("a.md", 1, "x", 1.0)); agent._label(Hit("b.md", 1, "y", 1.0))
    text, _ = agent.render_with_citations("Both say so [S1, S2].")
    assert text == "Both say so [1][2]."
