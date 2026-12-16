# Docs Q&A agent

[![CI](https://github.com/abdullah1234-bit/docs-qa-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/abdullah1234-bit/docs-qa-agent/actions/workflows/ci.yml)
[![Agent eval](https://github.com/abdullah1234-bit/docs-qa-agent/actions/workflows/agent-eval.yml/badge.svg)](https://github.com/abdullah1234-bit/docs-qa-agent/actions/workflows/agent-eval.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**An AI agent that answers questions about your PDFs and notes, with citations to the exact file and page.**

**▶ Live demo: [docs-app-agent.streamlit.app](https://docs-app-agent-zooezgkkfwaxg5w87ulm3c.streamlit.app/)** (runs on four small fictional sample documents)

- **Agentic RAG, no framework.** The model gets a `search_docs` tool and decides itself what to search for and whether to search again. The tool-calling loop is ~100 lines of plain Python, written for both **Google Gemini** and **Anthropic Claude**.
- **Hybrid search with re-ranking.** Keyword search (BM25, written by hand) and vector search (Chroma + MiniLM embeddings) are merged with Reciprocal Rank Fusion, then a cross-encoder re-ranks the candidates.
- **Measured, not guessed.** An eval set checks retrieval (Hit@k, MRR) and the full agent (correct answer, correct citation, admits "not found"). Retrieval evals run in **GitHub Actions on every push** and fail the build if quality drops.
- **Deployed.** Streamlit UI with a public demo mode (rate-limited, uploads off, free-tier key).

## Results

Retrieval quality on the sample corpus, measured in CI on every push (`python eval/run_eval.py --retrieval -k 3`). A hit means the chunk that actually contains the answer was returned, not just the right file.

<!-- RESULTS:START -->
| Search mode | Hit@1 | Hit@3 | MRR | ms / query |
|---|---|---|---|---|
| Vector only (embeddings) | 76% | 90% | 0.83 | 60 |
| Keyword only (BM25) | 90% | 95% | 0.93 | <1 |
| Hybrid (vector + BM25, RRF) | 81% | **100%** | 0.90 | 48 |
| **Hybrid + cross-encoder re-rank** (default) | **95%** | **100%** | **0.97** | 591 |

<sub>21 questions with a known answer chunk, 4 sample documents, GitHub Actions runner (CPU). Hit@1: the answer chunk is ranked first. MRR: mean reciprocal rank, 1.0 = always first.</sub>
<!-- RESULTS:END -->

What the numbers show: vector search ranks the wrong error code above "E-204" and misses two questions entirely ("How much vacation do I get?", "How long does the wireless box take to boot up?"). Keyword search misses the paraphrase "stop my kids going online late at night", because the manual says "set a bedtime". Hybrid finds every answer in the top 3, and the re-ranker puts the right chunk first for 20 of 21 questions (Hit@1 from 76% with vectors alone to 95%), at the cost of about half a second per search on a CPU. The corpus is small (4 documents, 21 answerable questions), so treat these as a sanity check rather than a benchmark: the point is that every change to chunking, search or prompts is now judged by numbers.

**Agent eval** (Gemini `gemini-3.5-flash-lite`, hybrid + re-rank): run it from the [Agent eval workflow](https://github.com/abdullah1234-bit/docs-qa-agent/actions/workflows/agent-eval.yml). Each run posts a results table on its page. Before this upgrade, the agent answered and cited 11 of 11 answerable questions correctly and handled the "not in the documents" question.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest (once per file)"]
        F[PDF / .md / .txt] --> L[loaders.py<br/>text per page]
        L --> C[chunking.py<br/>~600-char chunks]
        C --> E[embeddings.py<br/>MiniLM, 384-d]
        E --> DB[(Chroma<br/>vectors + text)]
    end

    subgraph Ask["Ask (every question)"]
        Q[Question] --> A{{Agent loop<br/>Gemini or Claude}}
        A -- "search_docs(query)" --> S
        subgraph S["Hybrid search (store.py)"]
            V[Vector search<br/>top 20] --> R[RRF fusion]
            B[BM25 keyword search<br/>top 20] --> R
            R --> X[Cross-encoder<br/>re-rank → top 5]
        end
        X -- "labelled chunks [S1] [S2]" --> A
        A --> ANS[Answer with<br/>file + page citations]
    end

    DB -.-> V
    DB -.-> B
```

## Quick start (Windows, Mac or Linux)

You need Python 3.10 or newer.

**1. Clone the repo and open a terminal in its folder.**

**2. Create a virtual environment and install the packages:**

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

**3. Add your Gemini key.** Copy `.env.example` to a new file called `.env` (Windows: `copy .env.example .env`, Mac/Linux: `cp .env.example .env`). Open `.env` and replace `paste-your-gemini-key-here` with your key from https://aistudio.google.com/apikey. `.env` is listed in `.gitignore`, so it won't be uploaded to GitHub.

**4. Load the sample documents and ask questions:**

```bash
python ingest.py sample_docs           # first run downloads an ~80 MB embedding model
python ask.py --search "E-442"         # raw search: free, no model call
python ask.py                          # chat in the terminal and watch the agent's steps
streamlit run app.py                   # web UI with file upload, opens in your browser
```

To use your own files: `python ingest.py C:\path\to\folder` (PDF, `.md`, `.txt`). Add `--reset` to clear the store first.

Run the offline tests (free, no key needed): `pytest`.

**Switching to Claude:** in `.env` set `DOCS_QA_PROVIDER=claude` and add `ANTHROPIC_API_KEY` (from https://platform.claude.com). Claude is paid per use but has built-in citations to the exact passage.

**Choosing the search mode:** `DOCS_QA_RETRIEVAL` in `.env` is one of `vector`, `bm25`, `hybrid`, `hybrid_rerank` (default). The Streamlit sidebar has the same switch, so you can compare modes on one question. The re-ranker downloads an ~80 MB model on first use; if it can't, search falls back to plain hybrid.

**Free-tier limits:** on the free tier, `gemini-3.5-flash` allows only about 20 requests per day, and one question uses 1 to 3 requests. That's roughly 8 questions a day. When you hit the limit you'll see `429 RESOURCE_EXHAUSTED`; it resets the next day. To keep going, add `DOCS_QA_GEMINI_MODEL=gemini-3.5-flash-lite` to `.env`. The quota is counted separately for each model. Gemini is also sometimes busy ("503 high demand"); the agent retries those automatically.

## How it works

| File | Concept | What to look at |
|---|---|---|
| `docs_qa/loaders.py` | Extraction | PDFs become text per page, so citations can name a page. Scanned PDFs have no text layer and would need OCR. |
| `docs_qa/chunking.py` | Chunking | Split on paragraphs first, then lines, then sentences. Overlap keeps a fact that straddles a boundary findable. |
| `docs_qa/embeddings.py` | Embeddings | A local model turns text into a 384-number vector. Similar meaning means nearby vectors. |
| `docs_qa/bm25.py` | Keyword search | BM25 from scratch: rare words count more, repeated words have diminishing returns, long chunks are penalised a little. Codes like `E-442` stay whole. |
| `docs_qa/store.py` | Hybrid search | Chroma for vectors, BM25 for keywords, merged with Reciprocal Rank Fusion: score = Σ 1 / (60 + rank). Uses ranks only, so the two score scales never need tuning. |
| `docs_qa/rerank.py` | Re-ranking | A cross-encoder reads the question and each candidate chunk *together*, which is more accurate than comparing two separate vectors. Too slow for the whole collection, so it only re-scores the top 20. |
| `docs_qa/agent.py` | Shared agent parts | The system prompt, the two tools (as JSON Schema), and `make_agent()`, which picks the provider. |
| `docs_qa/agent_gemini.py` | **Agent loop (Gemini)** | Call Gemini, run any tools it asks for, send results back, repeat until it answers. |
| `docs_qa/agent_claude.py` | **Agent loop (Claude)** | The same loop on the Claude API. |
| `eval/run_eval.py` | Evaluation | Retrieval metrics per search mode, and full-agent checks, so changes are judged by numbers. |

### Why hybrid search?

Vector search matches meaning: "vacation" finds "annual leave". But an embedding model has rarely seen `E-204` and squashes it into a vague "error code" direction, so the wrong error can rank first. BM25 matches `E-204` exactly but knows nothing about synonyms. Running both and fusing the rankings gets the strengths of each; the eval table above shows the effect.

### The agent loop

1. Send the conversation, the system prompt and two tool definitions (`search_docs`, `list_documents`) to the model.
2. If the model asked for tool calls (Gemini: `response.function_calls`; Claude: `stop_reason == "tool_use"`), run them and send **all** results back together in one user turn.
3. Otherwise the model has written its final answer. Stop.
4. `MAX_AGENT_STEPS` caps the loop so a confused model can't run forever.

Points worth noticing:

- **The model chooses the query.** It rewrites "can I meet Friday morning?" into something closer to how the handbook is phrased, and searches again if results look off-topic. That is the difference between an agent and a fixed pipeline.
- **The model's whole turn goes back into the history**, not just its text. Both APIs attach hidden data (Gemini's "thought signatures", Claude's thinking blocks) that must be returned unchanged.
- **Tool errors are returned to the model** instead of crashing, so it can recover.
- **Two ways to do citations:**
  - *Gemini (prompt-based):* each search hit is labelled `[S1]`, `[S2]`... The prompt asks the model to cite those labels, and `render_with_citations` maps them back to file and page. Labels the model invents are dropped rather than shown.
  - *Claude (built-in):* hits go back as `search_result` blocks with citations turned on, and the API returns structured citations pointing at the exact quoted passage.

## Evaluating

```bash
python eval/run_eval.py --retrieval -k 3 -v   # free: compare all four search modes, per question
python eval/run_eval.py                       # full agent: right answer, right citation, admits "not found"
```

`eval/questions.jsonl` holds 23 questions: 21 with an answer (each with the `evidence` text that the right chunk must contain) and 2 the documents can't answer, to check that the agent says so instead of making something up. The questions mix exact lookups ("What does E-442 mean?") with paraphrases ("How can I stop my kids from going online late at night?").

When you ingest your own documents, write 15 to 30 questions about them in the same format. Then change one thing at a time (chunk size, top-k, search mode, the system prompt) and compare scores.

### In CI

| Workflow | When | What | Cost |
|---|---|---|---|
| [CI](.github/workflows/ci.yml) | every push and pull request | unit tests, then the retrieval eval for all four modes; fails if `hybrid_rerank` Hit@3 drops below 90% | free, no API key |
| [Agent eval](.github/workflows/agent-eval.yml) | on demand, and Mondays | the full agent on every question with Gemini; fails below 80% fully passed | free tier, uses the `GEMINI_API_KEY` repository secret |

Both post a results table on the workflow run page. The API key lives only in GitHub's encrypted secrets (Settings → Secrets and variables → Actions), never in the code.

## Deploying

See [DEPLOY.md](DEPLOY.md) for the 10-minute Streamlit Community Cloud setup. With `DOCS_QA_DEMO=1` the app loads the sample documents itself, turns uploads off (all visitors share one store) and limits each visitor to 10 questions to protect the free quota.

## Ideas to extend it

1. **Better embeddings.** Swap `embeddings.py` for a stronger model and compare in the eval. Re-ingest after switching.
2. **Metadata filters.** Let the `search_docs` tool take an optional file name so the model can say "search only in the handbook".
3. **LLM-as-judge eval.** Write a reference answer per question and have a second model call grade each answer 1 to 5.
4. **Compare providers.** Run the agent eval with `DOCS_QA_PROVIDER=gemini` and `=claude` and write up the differences in accuracy, citations, speed and cost.
5. **Bigger eval set.** Ingest a real public document set (e.g. a product manual or EU regulation) with 50+ questions, so differences between search modes are statistically meaningful.
6. **Streaming.** Show the answer token by token in the UI.

## Project layout

```
docs-qa-agent/
├── docs_qa/            core library: config, loaders, chunking, embeddings, bm25, rerank, store, agent_*
├── ingest.py           CLI: load a folder into the store
├── ask.py              CLI: chat, or raw search with --search
├── app.py              Streamlit UI (and public demo mode)
├── eval/               questions.jsonl + run_eval.py
├── sample_docs/        four small fictional documents to try it on
├── tests/              offline tests (chunking, BM25, hybrid search, citations, the agent loop with a fake model)
├── .github/workflows/  CI (tests + retrieval eval) and the agent eval
├── DEPLOY.md           how to put the demo online
└── LEARNING_PLAN.md    step-by-step plan for working through this project
```
