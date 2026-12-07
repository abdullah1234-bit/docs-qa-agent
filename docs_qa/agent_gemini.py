"""The agent loop for Google Gemini (the default provider).

Gemini-specific details worth noticing:
- The SDK can run tools for you ("automatic function calling"). We switch
  that off so the loop stays visible: we read `response.function_calls`,
  run the tools ourselves and send back `function_response` parts.
- Gemini has no built-in citation feature for our own documents, so we
  do citations through the prompt: every search hit gets a label like [S3],
  the model is told to cite those labels, and `render_with_citations` maps
  them back to file + page afterwards.
- We append the model's whole `content` back to the history (not just the
  text), which keeps Gemini's hidden "thought signatures" intact.

The API key is read from the GEMINI_API_KEY environment variable (or .env).
"""
from __future__ import annotations

import json
import re
from typing import Callable

from google import genai
from google.genai import types

from .agent import BASE_PROMPT, LIST_TOOL, SEARCH_TOOL, Answer, Citation
from .config import GEMINI_MODEL, MAX_AGENT_STEPS
from .store import Hit, VectorStore

SYSTEM_PROMPT = BASE_PROMPT + """

How to cite: every search result starts with a label such as [S3]. After each sentence that uses a result, put its label in square brackets, e.g. "Staff get 25 days of leave [S1]." Use several labels if needed, e.g. [S1][S4]. Only cite labels that appeared in search results. Don't add a separate list of sources at the end; the app adds that."""

TOOLS = [types.Tool(function_declarations=[
    types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
    for t in (SEARCH_TOOL, LIST_TOOL)
])]

LABEL = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


class GeminiAgent:
    def __init__(self, store: VectorStore | None = None, client: genai.Client | None = None):
        self.store = store or VectorStore()
        # Reads GEMINI_API_KEY. The free tier often answers "503 high demand" or
        # "429 rate limit"; retry those a few times with growing waits.
        self.client = client or genai.Client(http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0, max_delay=60.0, http_status_codes=[429, 500, 503, 504])))
        self.contents: list[types.Content] = []   # the whole conversation
        self.labels: dict[str, Hit] = {}           # "S3" -> the chunk it points to
        self._label_of: dict[tuple, str] = {}      # chunk -> label, so repeats reuse a label

    def reset(self) -> None:
        self.contents, self.labels, self._label_of = [], {}, {}

    # ------------------------------------------------------------------ tools
    def _label(self, hit: Hit) -> str:
        key = (hit.source, hit.page, hit.text)
        if key not in self._label_of:
            label = f"S{len(self.labels) + 1}"
            self._label_of[key] = label
            self.labels[label] = hit
        return self._label_of[key]

    def _run_tool(self, name: str, args: dict, answer: Answer, log: Callable[[dict], None]) -> dict:
        if name == "search_docs":
            hits = self.store.search(args["query"])
            answer.searched_sources.update(h.source for h in hits)
            log({"type": "search", "query": args["query"],
                 "hits": [{"source": h.source, "page": h.page, "score": round(h.score, 3)} for h in hits]})
            if not hits:
                return {"result": "No documents have been ingested yet, or nothing matched."}
            text = "\n\n".join(f"[{self._label(h)}] {h.source} (p.{h.page}):\n{h.text}" for h in hits)
            return {"result": text}
        if name == "list_documents":
            sources = self.store.sources()
            log({"type": "list_documents", "count": len(sources)})
            return {"result": json.dumps(sources) if sources else "No documents ingested yet."}
        raise ValueError(f"Unknown tool: {name}")

    # ------------------------------------------------------------------- loop
    def ask(self, question: str, on_event: Callable[[dict], None] | None = None) -> Answer:
        """Answer one question. Follow-up questions reuse self.contents."""
        answer = Answer(text="", citations=[], trace=[], searched_sources=set())

        def log(event: dict) -> None:
            answer.trace.append(event)
            if on_event:
                on_event(event)

        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=TOOLS,
            # We run the loop ourselves, so turn off the SDK's automatic tool calling.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        for step in range(1, MAX_AGENT_STEPS + 1):
            response = self.client.models.generate_content(model=GEMINI_MODEL, contents=self.contents, config=config)
            usage = response.usage_metadata
            if usage:
                answer.input_tokens += usage.prompt_token_count or 0
                answer.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

            candidate = response.candidates[0] if response.candidates else None
            if candidate is None or candidate.content is None:
                answer.stop_reason = str(getattr(candidate, "finish_reason", None) or "blocked")
                answer.text = "Gemini returned no answer (it may have been blocked by a safety filter)."
                return answer
            answer.stop_reason = str(candidate.finish_reason)

            # Keep the model's full turn in the history, tool calls included.
            self.contents.append(candidate.content)

            calls = response.function_calls or []
            if calls:
                parts = []
                for call in calls:
                    args = dict(call.args or {})
                    log({"type": "tool_call", "step": step, "name": call.name, "input": args})
                    try:
                        result = self._run_tool(call.name, args, answer, log)
                    except Exception as e:  # report errors to the model instead of crashing
                        result = {"error": str(e)}
                    parts.append(types.Part.from_function_response(name=call.name, response=result))
                # All results for one turn go back together, as one user turn.
                self.contents.append(types.Content(role="user", parts=parts))
                continue

            text = "".join(p.text for p in candidate.content.parts or [] if p.text and not p.thought)
            answer.text, answer.citations = self.render_with_citations(text)
            if "MAX_TOKENS" in answer.stop_reason:
                answer.text += "\n\n_(Answer was cut off.)_"
            return answer

        answer.text = f"Stopped after {MAX_AGENT_STEPS} steps without a final answer."
        answer.stop_reason = "max_steps"
        return answer

    def render_with_citations(self, text: str) -> tuple[str, list[Citation]]:
        """Turn the model's [S3] labels into [1], [2] numbered by source page."""
        by_source: dict[str, Citation] = {}

        def replace(match: re.Match) -> str:
            numbers = []
            for label in re.split(r"\s*,\s*", match.group(1)):
                hit = self.labels.get(label)
                if hit is None:  # the model made up a label: drop it rather than mislead
                    continue
                source = f"{hit.source}#page={hit.page}"
                cit = by_source.get(source)
                if cit is None:
                    cit = by_source[source] = Citation(len(by_source) + 1, source, f"{hit.source} (p.{hit.page})")
                if hit.text not in cit.quotes:
                    cit.quotes.append(hit.text)
                if cit.number not in numbers:
                    numbers.append(cit.number)
            return "".join(f"[{n}]" for n in numbers)

        rendered = LABEL.sub(replace, text)
        rendered = re.sub(r"(\[\d+\])\s+(?=\[\d+\])", r"\1", rendered)  # "[1] [2]" -> "[1][2]"
        rendered = re.sub(r"(\[(\d+)\])(\[\2\])+", r"\1", rendered)       # "[1][1]" -> "[1]"
        return rendered.strip(), list(by_source.values())
