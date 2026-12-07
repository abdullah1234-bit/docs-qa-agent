"""The agent loop for Anthropic Claude (set DOCS_QA_PROVIDER=claude).

Claude-specific details worth noticing:
- stop_reason tells you why the model stopped: "tool_use", "end_turn", ...
- Search hits are returned as `search_result` blocks with citations turned
  on, so Claude's answer carries structured citations to exact passages.
- The full assistant content (thinking + tool_use blocks) goes back unchanged.
"""
from __future__ import annotations

import json
from typing import Callable

import anthropic

from .agent import BASE_PROMPT, LIST_TOOL, SEARCH_TOOL, Answer, Citation
from .config import CLAUDE_MODEL, EFFORT, MAX_AGENT_STEPS, MAX_TOKENS
from .store import VectorStore

SYSTEM_PROMPT = BASE_PROMPT


def _claude_tool(spec: dict) -> dict:
    # Claude calls the JSON Schema "input_schema". strict=True guarantees the
    # tool input matches the schema (requires additionalProperties: false).
    schema = {**spec["parameters"], "required": spec["parameters"].get("required", []), "additionalProperties": False}
    return {"name": spec["name"], "description": spec["description"], "input_schema": schema, "strict": True}


TOOLS = [_claude_tool(SEARCH_TOOL), _claude_tool(LIST_TOOL)]


class ClaudeAgent:
    def __init__(self, store: VectorStore | None = None, client: anthropic.Anthropic | None = None):
        self.store = store or VectorStore()
        # Anthropic() reads ANTHROPIC_API_KEY from the environment.
        self.client = client or anthropic.Anthropic()
        self.messages: list = []  # the whole conversation, kept for follow-up questions

    def reset(self) -> None:
        self.messages = []

    # ------------------------------------------------------------------ tools
    def _run_tool(self, name: str, args: dict, answer: Answer, log: Callable[[dict], None]) -> list[dict] | str:
        if name == "search_docs":
            hits = self.store.search(args["query"])
            answer.searched_sources.update(h.source for h in hits)
            log({"type": "search", "query": args["query"],
                                 "hits": [{"source": h.source, "page": h.page, "score": round(h.score, 3)} for h in hits]})
            if not hits:
                return "No documents have been ingested yet, or nothing matched."
            # search_result blocks tell Claude "this is retrieved text from <source>".
            # With citations enabled, Claude's reply will point at the exact
            # passages it used, and the API returns those as structured data.
            return [
                {
                    "type": "search_result",
                    "source": f"{h.source}#page={h.page}",
                    "title": f"{h.source} (p.{h.page})",
                    "content": [{"type": "text", "text": h.text}],
                    "citations": {"enabled": True},
                }
                for h in hits
            ]
        if name == "list_documents":
            sources = self.store.sources()
            log({"type": "list_documents", "count": len(sources)})
            return json.dumps(sources) if sources else "No documents ingested yet."
        raise ValueError(f"Unknown tool: {name}")

    # ------------------------------------------------------------------- loop
    def ask(self, question: str, on_event: Callable[[dict], None] | None = None) -> Answer:
        """Answer one question. Follow-up questions reuse self.messages."""
        answer = Answer(text="", citations=[], trace=[], searched_sources=set())

        def log(event: dict) -> None:
            answer.trace.append(event)
            if on_event:
                on_event(event)

        self.messages.append({"role": "user", "content": question})

        for step in range(1, MAX_AGENT_STEPS + 1):
            response = self.client.beta.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=self.messages,
                # Opus 5.5 always thinks; "summarized" lets us show a readable
                # summary of that reasoning in the trace.
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": EFFORT},
                # If a safety classifier declines, the API retries on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            answer.input_tokens += response.usage.input_tokens
            answer.output_tokens += response.usage.output_tokens
            answer.stop_reason = response.stop_reason

            # Always append the full content (thinking + text + tool_use blocks),
            # never just the text: the API needs it unchanged on the next call.
            self.messages.append({"role": "assistant", "content": response.content})

            for block in response.content:
                if block.type == "thinking" and block.thinking:
                    log({"type": "thinking", "step": step, "text": block.thinking})

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    log({"type": "tool_call", "step": step, "name": block.name, "input": block.input})
                    try:
                        content = self._run_tool(block.name, block.input, answer, log)
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
                    except Exception as e:  # report errors to Claude instead of crashing
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": f"Error: {e}", "is_error": True})
                # All results for one turn go back in ONE user message.
                self.messages.append({"role": "user", "content": tool_results})
                continue

            if response.stop_reason == "pause_turn":
                continue  # server paused a long turn; sending it back resumes it

            if response.stop_reason == "refusal":
                answer.text = "Claude declined to answer this request."
            elif response.stop_reason == "max_tokens":
                answer.text, answer.citations = render_with_citations(response.content)
                answer.text += "\n\n_(Answer was cut off: increase MAX_TOKENS.)_"
            else:  # "end_turn"
                answer.text, answer.citations = render_with_citations(response.content)
            return answer

        answer.text = f"Stopped after {MAX_AGENT_STEPS} steps without a final answer."
        answer.stop_reason = "max_steps"
        return answer


def render_with_citations(content) -> tuple[str, list[Citation]]:
    """Join the text blocks and turn structured citations into [n] markers.

    With citations on, Claude's reply arrives as several text blocks. A block
    that relies on a source carries a `citations` list; each entry says which
    search_result it came from and quotes the exact text (`cited_text`).
    """
    parts: list[str] = []
    by_source: dict[str, Citation] = {}
    for block in content:
        if block.type != "text":
            continue
        parts.append(block.text)
        markers = []
        for c in block.citations or []:
            if c.type != "search_result_location":
                continue
            cit = by_source.get(c.source)
            if cit is None:
                cit = by_source[c.source] = Citation(len(by_source) + 1, c.source, c.title or c.source)
            if c.cited_text and c.cited_text not in cit.quotes:
                cit.quotes.append(c.cited_text)
            if f"[{cit.number}]" not in markers:
                markers.append(f"[{cit.number}]")
        if markers:
            parts.append("".join(markers))
    return "".join(parts).strip(), list(by_source.values())
