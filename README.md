# Docs Q&A agent

Ask questions about your own PDFs and notes and get answers with citations to the exact file and page.

It is a retrieval-augmented generation (RAG) app built as an **agent**: the model gets a `search_docs` tool and decides for itself when to search, what to search for, and whether to search again before answering. The agent loop is plain Python with no framework, so you can see every step.

It runs on **Google Gemini** by default (free tier) and can switch to **Anthropic Claude** with one setting. Both loops are written by hand, side by side, so you can compare how two real LLM APIs do tool calling.

A real session on the sample docs, with Gemini:

```
you> Can I book a team meeting on Friday morning, and how many days can I work from home?
  -> search_docs({'query': 'work from home policy remote work days per week Friday meetings'})
     0.54  employee_handbook.md p.1
     0.39  employee_handbook.md p.1
No, you cannot book a team meeting on Friday morning. Fridays are "focus Fridays," during which
no internal meetings may be scheduled before 13:00 [1]. You can work remotely up to 3 days per week [1].
  [1] employee_handbook.md (p.1)
```

## Quick start (Windows, Mac or Linux)

You need Python 3.10 or newer.

**1. Unzip the project and open a terminal in its folder.**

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
python ask.py --search "leave policy"  # raw vector search: free, no model call
python ask.py                          # chat in the terminal and watch the agent's steps
streamlit run app.py                   # web UI with file upload, opens in your browser
```

To use your own files: `python ingest.py C:\path\to\folder` (PDF, `.md`, `.txt`). Add `--reset` to clear the store first.

Run the offline tests (free, no key needed): `pytest`.

**Switching to Claude:** in `.env` set `DOCS_QA_PROVIDER=claude` and add `ANTHROPIC_API_KEY` (from https://platform.claude.com). Claude is paid per use but has built-in citations to the exact passage.

**Free-tier limits:** on the free tier, `gemini-3.5-flash` allows only about 20 requests per day, and one question uses 1 to 3 requests. That's roughly 8 questions a day. When you hit the limit you'll see `429 RESOURCE_EXHAUSTED`; it resets the next day. To keep going, add `DOCS_QA_GEMINI_MODEL=gemini-3.5-flash-lite` to `.env`. The quota is counted separately for each model, and Flash Lite passed the same eval. Gemini is also sometimes busy ("503 high demand"); the agent retries those automatically.

## How it works

```
 INGEST (once per file)                          ASK (every question)

 file.pdf ─► loaders.py ─► chunking.py ─►         question
              pages        ~600-char chunks          │
                              │                      ▼
                        embeddings.py           ┌──────────────┐  tool call: search_docs("...")
                        text ─► 384-d vector    │ Gemini/Claude│ ─────────────────────────┐
                              │                 │ (agent_*.py) │ ◄──── labelled chunks ───┤
                              ▼                 └──────────────┘                          │
                         store.py (Chroma) ◄──────── nearest-neighbour search ◄───────────┘
                                                       │ final answer
                                                       ▼
                                                 answer + [1] citations
```

| File | Concept | What to look at |
|---|---|---|
| `docs_qa/loaders.py` | Extraction | PDFs become text per page, so citations can name a page. Scanned PDFs have no text layer and would need OCR. |
| `docs_qa/chunking.py` | Chunking | Split on paragraphs first, then lines, then sentences. Overlap keeps a fact that straddles a boundary findable. |
| `docs_qa/embeddings.py` | Embeddings | A local model turns text into a 384-number vector. Similar meaning means nearby vectors. |
| `docs_qa/store.py` | Vector database | Chroma stores vectors on disk and returns the nearest ones by cosine similarity. |
| `docs_qa/agent.py` | Shared agent parts | The system prompt, the two tools (as JSON Schema), and `make_agent()`, which picks the provider. |
| `docs_qa/agent_gemini.py` | **Agent loop (Gemini)** | Call Gemini, run any tools it asks for, send results back, repeat until it answers. |
| `docs_qa/agent_claude.py` | **Agent loop (Claude)** | The same loop on the Claude API. |
| `eval/run_eval.py` | Evaluation | Measures retrieval recall and answer/citation accuracy, so changes are judged by numbers. |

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
- **Gemini settings:** `gemini-3.5-flash` (change `DOCS_QA_GEMINI_MODEL`). The SDK's automatic function calling is switched off on purpose so the loop stays visible.
- **Claude settings:** `claude-opus-5-5`, effort `medium` (`DOCS_QA_EFFORT`), adaptive thinking with summarised reasoning shown in the trace, and server-side refusal fallbacks enabled.

## Evaluating

```bash
python eval/run_eval.py --retrieval -k 3   # free: is the right file in the top 3 search hits?
python eval/run_eval.py                    # full agent: right answer, right citation, admits "not found"
```

`eval/questions.jsonl` holds 12 questions for the sample docs, including one the docs can't answer, to check that the agent says so instead of making something up. When you ingest your own documents, write 15 to 30 questions about them in the same format. Then change one thing at a time (chunk size, top-k, the system prompt, the effort level) and compare scores.

Costs: the full eval makes about 25 to 40 model calls. On Gemini's free tier that costs nothing but can hit rate limits; questions that fail with an API error are reported and counted as not passed. On Claude, check token counts in the output against https://platform.claude.com/docs/en/about-claude/pricing.

## Ideas to extend it (good for a portfolio)

1. **Hybrid search.** Add keyword search (BM25) next to vector search and merge the results. Vectors miss exact codes and names, keywords miss paraphrases.
2. **Better embeddings.** Swap `embeddings.py` for a hosted embeddings API (Anthropic's docs point to Voyage AI) and compare recall in the eval. Re-ingest after switching.
3. **Metadata filters.** Let the `search_docs` tool take an optional file name so Claude can say "search only in the handbook".
4. **Re-ranking.** Fetch 20 hits, then re-score them with a cross-encoder and keep the best 5.
5. **LLM-as-judge eval.** Write a reference answer per question and have a second model call grade each answer 1 to 5.
8. **Compare providers.** Run the eval with `DOCS_QA_PROVIDER=gemini` and `=claude` and write up the differences in accuracy, citations, speed and cost.
6. **Streaming.** Show the answer token by token in the UI with `client.beta.messages.stream(...)`.
7. **Deploy.** Put the Streamlit app on Streamlit Community Cloud or Hugging Face Spaces with the sample docs, and link it from your CV.

Once you understand this hand-written loop, compare it with the helpers that write the loop for you: Gemini's automatic function calling, Anthropic's SDK tool runner, or a hosted option like Claude Managed Agents. Knowing what those abstractions do underneath is the point of this project.

## Project layout

```
docs-qa-agent/
├── docs_qa/            core library (config, loaders, chunking, embeddings, store, agent_gemini, agent_claude)
├── ingest.py           CLI: load a folder into the vector store
├── ask.py              CLI: chat, or raw search with --search
├── app.py              Streamlit UI
├── eval/               questions.jsonl + run_eval.py
├── sample_docs/        three small fictional documents to try it on
├── tests/              offline tests (chunking, Gemini citations, and the Claude loop with a fake model)
└── LEARNING_PLAN.md    step-by-step plan for working through this project
```
