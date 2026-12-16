# Learning plan: how this agent works, one step at a time

Each step takes an evening or two. Do the "try it" tasks; reading alone won't make it stick. Keep a short notes file of what surprised you, which becomes great material for a blog post or interview answers.

## Step 1: Run it end to end (day 1)
- Follow the Quick start in the README. Ingest `sample_docs`, ask 5 questions in `ask.py`, then try the Streamlit UI.
- **Try it:** ask something the docs don't cover ("What is the parental leave policy?"). Does it admit it doesn't know?
- **Understand:** what are the two phases (ingest, ask), and what is stored in `.chroma/`?

## Step 2: Embeddings and vector search (days 2-3)
- Read `embeddings.py` and `store.py`.
- **Try it:** `python ask.py --search "time off"` versus `--search "vacation"` versus `--search "annual leave"`. The words differ but the results should match. Then search for an exact code or name and see where pure vector search struggles.
- **Try it:** in a Python shell, embed two sentences and compute their cosine similarity yourself with plain Python.
- **Understand:** why does similarity of meaning become distance between vectors? Why must you re-ingest after changing the embedding model?

## Step 3: Chunking (days 4-5)
- Read `chunking.py` and run `pytest tests/test_chunking.py`.
- **Try it:** set `CHUNK_SIZE` to 200 and then 2000 in `config.py`, re-ingest with `--reset`, and run `python eval/run_eval.py --retrieval -k 1`. Write down the scores.
- **Understand:** the trade-off between small chunks (precise but lose context) and big chunks (context but blurry matches).

## Step 4: Tool use, the heart of an agent (days 6-8)
- Read `agent.py`, then `agent_gemini.py` slowly. Then open `agent_claude.py` next to it: the loop has the same shape on both APIs. `tests/test_agent_loop.py` fakes the model so you can see exactly what goes back and forth.
- **Try it:** in `agent_gemini.py`, add `print(self.contents)` at the end of `ask()` and read one full conversation: your question, the model's function call, your function response, the model's answer.
- **Try it:** add a third tool, for example `get_page(source, page)` that returns a whole page, and watch when the model chooses to use it.
- **Understand:** who decides to call a tool (the model) and who actually runs it (your code)? What does `stop_reason` tell you at each step?

## Step 5: Prompting and grounding (days 9-10)
- Read `BASE_PROMPT` in `agent.py`, the citation instructions in `agent_gemini.py`, and the tool descriptions. These are instructions to the model, and the wording matters.
- **Try it:** delete the line about saying so when the documents don't contain the answer, re-run the full eval and compare `not_found_ok`. Put it back.
- **Understand:** why citations reduce hallucination. Compare prompt-based citations (Gemini: labels the model must copy correctly) with Claude's built-in citations (the API points at the exact quote).

## Step 6: Evaluation (days 11-12)
- Write 20 questions about **your own** documents in a new `.jsonl` file and run `python eval/run_eval.py --questions yours.jsonl`.
- **Try it:** change one setting at a time (top-k, chunk size, effort) and keep a table of results.
- **Understand:** why you measure before tuning, and the difference between retrieval quality and answer quality.

## Step 7: Extend and ship (week 3 onwards)
- Hybrid search and re-ranking are now built in: read `bm25.py`, `store.py` and `rerank.py`, run `python eval/run_eval.py --retrieval -k 1 -v`, and be ready to explain in an interview why each mode wins or loses on specific questions.
- Pick one or two items from "Ideas to extend it" in the README. An LLM-as-judge eval is the most impressive next step to explain in interviews.
- Deploy the Streamlit app with the sample docs and put the link on your CV and GitHub.
- Write a short README section with your eval numbers before and after your improvement. Concrete numbers ("recall@3 from 72% to 91% with hybrid search") stand out on a CV.

## CV line you can earn by the end
> Built a retrieval-augmented agent in Python on the Gemini and Claude APIs that answers questions over personal PDFs with page-level citations: custom chunking, local embeddings with Chroma, a hand-written tool-use loop, a Streamlit UI and an evaluation harness measuring retrieval recall and answer accuracy.
