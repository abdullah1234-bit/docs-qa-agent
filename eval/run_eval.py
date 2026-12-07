"""A small evaluation harness. Measure before you tweak!

Two levels:

  python eval/run_eval.py --retrieval   # free, no API calls: does vector search
                                        # put the right file in the top-k?
  python eval/run_eval.py               # full agent: right answer, right citation?

Checks per question (full mode):
  - answer_ok:   every `must_include` string appears in the answer (case-insensitive)
  - cited_ok:    the expected file is among the cited sources
  - not_found_ok (for questions the docs can't answer): the agent admits it
                 instead of inventing an answer

Keyword checks are crude but cheap and deterministic. A natural next step is an
"LLM-as-judge" that grades answers against a reference answer.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docs_qa.agent import make_agent  # noqa: E402
from docs_qa.store import VectorStore  # noqa: E402

HERE = Path(__file__).parent
NOT_FOUND_PHRASES = ["not", "no information", "doesn't", "does not", "couldn't", "could not", "don't"]


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def retrieval_eval(questions: list[dict], k: int) -> None:
    store = VectorStore()
    hits = 0
    scored = [q for q in questions if q.get("expected_source")]
    for q in scored:
        results = store.search(q["question"], k=k)
        sources = [h.source for h in results]
        ok = q["expected_source"] in sources
        rank = sources.index(q["expected_source"]) + 1 if ok else None
        hits += ok
        print(f"{'✓' if ok else '✗'} rank={rank}  {q['question']}")
    print(f"\nRecall@{k}: {hits}/{len(scored)} = {hits / len(scored):.0%}")


def agent_eval(questions: list[dict]) -> None:
    rows = []
    for q in questions:
        agent = make_agent()  # fresh conversation per question
        t = time.time()
        try:
            ans = agent.ask(q["question"])
        except Exception as e:  # e.g. rate limit: record it and keep going
            print(f"ERROR  {q['question']}: {str(e)[:120]}")
            failed = {"not_found_ok": False} if q.get("expect_not_found") else {"answer_ok": False, "cited_ok": False}
            rows.append({**failed, "question": q["question"], "error": str(e), "searches": 0, "seconds": 0, "tokens": 0})
            continue
        text = ans.text.lower()
        cited = {c.source.split("#")[0] for c in ans.citations}
        searches = sum(1 for e in ans.trace if e["type"] == "search")
        if q.get("expect_not_found"):
            row = {"not_found_ok": any(p in text for p in NOT_FOUND_PHRASES)}
        else:
            row = {
                "answer_ok": all(s.lower() in text for s in q["must_include"]),
                "cited_ok": q["expected_source"] in cited,
            }
        row.update(question=q["question"], searches=searches, seconds=round(time.time() - t, 1),
                   tokens=ans.input_tokens + ans.output_tokens, answer=ans.text)
        rows.append(row)
        marks = " ".join(f"{k}={'✓' if v else '✗'}" for k, v in row.items() if k.endswith("_ok"))
        print(f"{marks}  searches={searches}  {q['question']}")

    errors = sum(1 for r in rows if "error" in r)
    if errors:
        print(f"\n{errors} question(s) failed with an API error (see above); they count as not passed.")

    def rate(key):
        vals = [r[key] for r in rows if key in r]
        return f"{sum(vals)}/{len(vals)}" if vals else "-"

    print(f"\nanswer_ok {rate('answer_ok')}   cited_ok {rate('cited_ok')}   not_found_ok {rate('not_found_ok')}")
    print(f"avg searches/question {sum(r['searches'] for r in rows) / len(rows):.1f}   "
          f"total tokens {sum(r['tokens'] for r in rows)}")
    out = HERE / "results" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"Full answers saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true", help="only test vector search (no API calls)")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    args = ap.parse_args()
    qs = load_questions(args.questions)
    retrieval_eval(qs, args.k) if args.retrieval else agent_eval(qs)
