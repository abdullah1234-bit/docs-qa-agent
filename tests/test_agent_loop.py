"""Tests the agent loop with a fake Claude client, so it runs offline and free.

The fake returns a scripted sequence of responses: first a tool call, then a
final answer with a citation. This shows exactly what the loop sends back.
"""
from types import SimpleNamespace as NS

from docs_qa.agent_claude import ClaudeAgent
from docs_qa.store import Hit


class FakeStore:
    def search(self, query, k=5):
        return [Hit("handbook.md", 1, "Full-time employees receive 25 days of paid annual leave.", 0.8)]

    def sources(self):
        return {"handbook.md": 1}


def usage():
    return NS(input_tokens=10, output_tokens=5)


class FakeMessages:
    def __init__(self):
        self.calls = []
        self.script = [
            NS(stop_reason="tool_use", usage=usage(), content=[
                NS(type="tool_use", id="tu_1", name="search_docs", input={"query": "annual leave days"}),
            ]),
            NS(stop_reason="end_turn", usage=usage(), content=[
                NS(type="text", text="You get 25 days of annual leave.", citations=[
                    NS(type="search_result_location", source="handbook.md#page=1", title="handbook.md (p.1)",
                       cited_text="Full-time employees receive 25 days of paid annual leave."),
                ]),
            ]),
        ]

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.script[len(self.calls) - 1]


def test_loop_calls_tool_then_answers():
    fake = FakeMessages()
    agent = ClaudeAgent(store=FakeStore(), client=NS(beta=NS(messages=fake)))
    ans = agent.ask("How much leave do I get?")

    assert len(fake.calls) == 2
    assert ans.text == "You get 25 days of annual leave.[1]"
    assert ans.citations[0].title == "handbook.md (p.1)"
    assert ans.searched_sources == {"handbook.md"}
    # user question, assistant tool_use, user tool_result, assistant answer
    roles = [m["role"] for m in agent.messages]
    assert roles == ["user", "assistant", "user", "assistant"]
    tool_result = agent.messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "tu_1"
    assert tool_result["content"][0]["type"] == "search_result"
