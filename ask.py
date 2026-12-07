"""Chat with your documents in the terminal, and watch the agent work.

    python ask.py                 # interactive chat
    python ask.py "What is ...?"  # one question
    python ask.py --search "leave policy"   # raw vector search, no Claude (free)
"""
import sys

from docs_qa.agent import make_agent
from docs_qa.store import VectorStore

DIM, RESET = "\033[2m", "\033[0m"


def show(event: dict) -> None:
    if event["type"] == "thinking":
        print(f"{DIM}  thinking: {event['text'][:300]}{RESET}")
    elif event["type"] == "tool_call":
        print(f"{DIM}  -> {event['name']}({event['input']}){RESET}")
    elif event["type"] == "search":
        for h in event["hits"]:
            print(f"{DIM}     {h['score']:.2f}  {h['source']} p.{h['page']}{RESET}")


def print_answer(ans) -> None:
    print("\n" + ans.text + "\n")
    for c in ans.citations:
        print(f"  [{c.number}] {c.title}")
        for q in c.quotes[:2]:
            print(f'{DIM}      "{q.strip()[:160]}"{RESET}')
    print(f"{DIM}  ({ans.input_tokens} in / {ans.output_tokens} out tokens){RESET}\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--search"]:
        for h in VectorStore().search(" ".join(args[1:])):
            print(f"{h.score:.3f}  {h.source} p.{h.page}\n    {h.text[:200]!r}\n")
        sys.exit()

    agent = make_agent()
    if args:
        print_answer(agent.ask(" ".join(args), on_event=show))
        sys.exit()

    print("Ask about your documents. Commands: /reset (new conversation), /quit")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in {"/quit", "/exit"}:
            break
        if q == "/reset":
            agent.reset(); print("(conversation cleared)"); continue
        if q:
            print_answer(agent.ask(q, on_event=show))
