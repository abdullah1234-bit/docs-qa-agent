"""A small evaluation harness. Measure before you tweak!

Two levels:

  python eval/run_eval.py --retrieval   # free, no API calls: compares the four search
                                        # modes (vector, bm25, hybrid, hybrid_rerank)
  python eval/run_eval.py               # full agent: right answer, right citation?

Retrieval metrics (per search mode, over questions that have an answer):
  - Hit@1:     the chunk that holds the answer (its `evidence` text) is ranked first
  - Hit@k:     that chunk is somewhere in the top k
  - MRR:       mean reciprocal rank of that chunk (1.0 = always first, 0.5 = always second)
  - FileRecall@k: at least one chunk from the right file is in the top k (coarser)

Agent checks per question:
  - answer_ok:   every `must_include` string appears in the answer (case-insensitive)
  - cited_ok:    the expected file is among the cited sources
  - not_found_ok (for questions the docs can't answer): the agent admits it
                 instead of inventing an answer

Keyword checks are crude but cheap and deterministic. A natural next step is an
"LLM-as-judge" that grades answers against a reference answer.

--summary FILE appends a Markdown results table to FILE. In GitHub Actions,
pass $GITHUB_STEP_SUMMARY so the table shows on the workflow run page.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docs_qa.config import RETRIEVAL_MODES  # noqa: E402
from docs_qa import rerank  # noqa: E402
from docs_qa.store import VectorStore  # noqa: E402

HERE = Path(__file__).parent
NOT_FOUND_PHRASES = ["not", "no information", "doesn't", "does not", "couldn't", "could not", "don't"]


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_summary(path: Path | None, markdown: str) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(markdown + "\n")


def retrieval_eval(questions: list[dict], k: int, modes: list[str], verbose: bool) -> dict[str, dict]:
    store = VectorStore()
    if store.count() == 0:
        sys.exit("The store is empty. Run: python ingest.py sample_docs")
    scored = [q for q in questions if q.get("expected_source")]
    results: dict[str, dict] = {}
    for mode in modes:
        hit = hit1 = file_hit = 0
        rr = 0.0
        t = time.time()
        for q in scored:
            hits = store.search(q["question"], k=k, mode=mode)
            needles = [q.get("evidence")] if q.get("evidence") else q["must_include"]
            rank = next((i for i, h in enumerate(hits, 1) if h.source == q["expected_source"]
                         and all(n.lower() in h.text.lower() for n in needles)), None)
            hit += rank is not None
            hit1 += rank == 1
            rr += 1 / rank if rank else 0.0
            file_hit += any(h.source == q["expected_source"] for h in hits)
            if verbose:
                print(f"  [{mode:13}] {'✓' if rank else '✗'} rank={rank}  {q['question']}")
        n = len(scored)
        reranked = mode != "hybrid_rerank" or rerank.available()
        results[mode] = {"hit1": hit1 / n, "hit": hit / n, "reranker_loaded": reranked, "mrr": rr / n, "file_recall": file_hit / n,
                         "ms_per_query": 1000 * (time.time() - t) / n, "n": n}
    return results


def retrieval_table(results: dict[str, dict], k: int) -> str:
    rows = [f"| Search mode | Hit@1 | Hit@{k} | MRR | FileRecall@{k} | ms / query |", "|---|---|---|---|---|---|"]
    for mode, r in results.items():
        note = "" if r["reranker_loaded"] else " (re-ranker not loaded: same as hybrid)"
        rows.append(f"| `{mode}`{note} | {r['hit1']:.0%} | {r['hit']:.0%} | {r['mrr']:.2f} | {r['file_recall']:.0%} "
                    f"| {r['ms_per_query']:.0f} |")
    n = next(iter(results.values()))["n"]
    return "\n".join(rows) + f"\n\n{n} questions with a known answer chunk, sample_docs/ corpus."


def agent_eval(questions: list[dict], delay: float = 0.0, summary: Path | None = None) -> float:
    from docs_qa.agent import make_agent
    from docs_qa.config import GEMINI_MODEL, PROVIDER, RETRIEVAL_MODE

    rows = []
    for i, q in enumerate(questions):
        if i and delay:
            time.sleep(delay)  # stay under free-tier requests-per-minute limits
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

    # A question passes when all of its checks pass.
    passed = sum(all(v for k, v in r.items() if k.endswith("_ok")) for r in rows)
    model = GEMINI_MODEL if PROVIDER == "gemini" else PROVIDER
    write_summary(summary, "\n".join([
        f"### Agent eval ({model}, retrieval `{RETRIEVAL_MODE}`)", "",
        "| Questions fully passed | Answer correct | Correct file cited | Admits \"not found\" | API errors | Avg searches / question |",
        "|---|---|---|---|---|---|",
        f"| **{passed}/{len(rows)}** | {rate('answer_ok')} | {rate('cited_ok')} | {rate('not_found_ok')} | {errors} | "
        f"{sum(r['searches'] for r in rows) / len(rows):.1f} |", "",
    ]))
    return passed / len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true", help="only test search (no API calls)")
    ap.add_argument("-k", type=int, default=3, help="top-k for retrieval metrics")
    ap.add_argument("--mode", default="all", help=f"retrieval mode to test: all, or one of {RETRIEVAL_MODES}")
    ap.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    ap.add_argument("--summary", type=Path, default=os.getenv("EVAL_SUMMARY") or None,
                    help="append a Markdown results table to this file (e.g. $GITHUB_STEP_SUMMARY)")
    ap.add_argument("--min-hit", type=float, default=None,
                    help="retrieval: exit with an error if Hit@k of the default mode is below this (0..1)")
    ap.add_argument("--min-pass", type=float, default=None,
                    help="agent: exit with an error if the share of fully passed questions is below this (0..1)")
    ap.add_argument("--delay", type=float, default=0.0, help="agent: seconds to wait between questions")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    qs = load_questions(args.questions)

    if args.retrieval:
        modes = list(RETRIEVAL_MODES) if args.mode == "all" else [args.mode]
        res = retrieval_eval(qs, args.k, modes, args.verbose)
        table = retrieval_table(res, args.k)
        print("\n" + table)
        write_summary(args.summary, f"### Retrieval eval (top {args.k})\n\n{table}\n")
        out = HERE / "results" / "retrieval.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"k": args.k, "modes": res}, indent=2))
        if args.min_hit is not None:
            from docs_qa.config import RETRIEVAL_MODE
            gate = RETRIEVAL_MODE if RETRIEVAL_MODE in res else modes[-1]
            if res[gate]["hit"] < args.min_hit:
                sys.exit(f"FAIL: Hit@{args.k} for {gate} is {res[gate]['hit']:.0%}, below {args.min_hit:.0%}")
            print(f"OK: Hit@{args.k} for {gate} is {res[gate]['hit']:.0%} (threshold {args.min_hit:.0%})")
    else:
        score = agent_eval(qs, args.delay, args.summary)
        if args.min_pass is not None and score < args.min_pass:
            sys.exit(f"FAIL: {score:.0%} of questions fully passed, below {args.min_pass:.0%}")
