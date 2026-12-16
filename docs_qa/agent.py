"""Step 5: the agent. Shared pieces used by both model providers.

A plain RAG pipeline always does: search(question) -> stuff results in the
prompt -> answer. Here the model is given a `search_docs` TOOL and decides for
itself whether to search, what query to use, and whether to search again
with a better query before answering.

The loop is the same for every provider:

    1. Send the conversation + tool definitions to the model.
    2. If the model asked to call tools: run them, append the results to the
       conversation, go back to 1.
    3. Otherwise the model has written its final answer. Stop.
    4. Cap the number of steps so a confused model can't loop forever.

Each provider's API spells this slightly differently, so there is one file
per provider:
    agent_gemini.py  - Google Gemini (default, free tier)
    agent_claude.py  - Anthropic Claude
Read them side by side: the shape of the loop is identical.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import PROVIDER, TOP_K

# Tools, described in plain JSON Schema. Both providers accept this format.
SEARCH_TOOL = {
    "name": "search_docs",
    "description": (
        "Search the user's ingested documents (PDFs, notes). Combines keyword matching (exact words, "
        "codes, names) with semantic matching (meaning, paraphrases). "
        f"Returns the {TOP_K} most relevant text chunks with their file name and page. "
        "Phrase the query the way the answer would be written in the document, not as a question to a person. "
        "Call it again with a different query if results are off-topic or incomplete."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, e.g. 'annual leave days for full-time staff'"},
        },
        "required": ["query"],
    },
}
LIST_TOOL = {
    "name": "list_documents",
    "description": "List the files that have been ingested, with how many chunks each has.",
    "parameters": {"type": "object", "properties": {}},
}

BASE_PROMPT = """You answer questions about the user's personal documents.

You can only see those documents through the search_docs tool, so search before answering any question about their content. If the first results don't cover the question, search again with different wording (synonyms, the specific term the document would likely use, or a narrower sub-question). Use list_documents when the user asks what is available or when you need a file name.

Base every factual statement on the search results and cite them. If the documents don't contain the answer, say so plainly instead of guessing; you may then add general knowledge only if you label it clearly as not coming from their documents.

Keep answers concise and well organised."""


@dataclass
class Citation:
    number: int
    source: str       # e.g. "handbook.pdf#page=3"
    title: str        # e.g. "handbook.pdf (p.3)"
    quotes: list[str] = field(default_factory=list)


@dataclass
class Answer:
    text: str                      # answer with [1], [2] markers
    citations: list[Citation]
    trace: list[dict]              # every step the agent took, for learning/debugging
    searched_sources: set[str]     # every file that came back from a search
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


def make_agent(provider: str | None = None, **kwargs):
    """Create the agent for the configured provider (DOCS_QA_PROVIDER)."""
    provider = (provider or PROVIDER).lower()
    if provider == "gemini":
        from .agent_gemini import GeminiAgent
        return GeminiAgent(**kwargs)
    if provider == "claude":
        from .agent_claude import ClaudeAgent
        return ClaudeAgent(**kwargs)
    raise ValueError(f"Unknown provider {provider!r}; use 'gemini' or 'claude'")
