"""Streamlit UI:  streamlit run app.py

Public demo mode (set DOCS_QA_DEMO=1, e.g. in Streamlit Cloud secrets):
  - the sample documents are loaded automatically on start-up
  - uploads are switched off, because the store is shared by every visitor
  - each visitor gets a limited number of questions, to protect the API quota
"""
import os
from pathlib import Path

import streamlit as st

# On Streamlit Community Cloud, keys live in "secrets", not in a .env file.
# Copy top-level secrets into environment variables before docs_qa reads its config.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))
except Exception:  # no secrets file locally: that's fine, .env is used instead
    pass

from docs_qa.agent import make_agent  # noqa: E402
from docs_qa.config import RETRIEVAL_MODE, RETRIEVAL_MODES  # noqa: E402
from docs_qa.store import VectorStore  # noqa: E402
from ingest import ingest  # noqa: E402

DEMO = os.getenv("DOCS_QA_DEMO", "0") == "1"
DEMO_MAX_QUESTIONS = int(os.getenv("DOCS_QA_DEMO_MAX_QUESTIONS", "10"))
REPO_URL = os.getenv("DOCS_QA_REPO_URL", "https://github.com/abdullah1234-bit/docs-qa-agent")
SAMPLE_DOCS = Path(__file__).parent / "sample_docs"
EXAMPLES = [
    "What does router error E-442 mean?",
    "How much vacation do I get per year?",
    "My sourdough came out flat and dense. Why?",
    "What is the company's parental leave policy?",
]
MODE_LABELS = {
    "hybrid_rerank": "Hybrid + re-rank (best)",
    "hybrid": "Hybrid (keywords + vectors)",
    "vector": "Vectors only",
    "bm25": "Keywords only (BM25)",
}

st.set_page_config(page_title="Docs Q&A agent", page_icon="📚")


@st.cache_resource
def get_store() -> VectorStore:
    store = VectorStore()
    if DEMO and store.count() == 0:
        ingest(SAMPLE_DOCS, store)
    return store


class SessionStore:
    """Wraps the shared store so each visitor can pick their own search mode."""

    def __init__(self, store: VectorStore, mode: str):
        self.store, self.mode = store, mode

    def search(self, query: str, k: int | None = None):
        return self.store.search(query, mode=self.mode) if k is None else self.store.search(query, k=k, mode=self.mode)

    def sources(self):
        return self.store.sources()


store = get_store()
if "agent" not in st.session_state:
    st.session_state.session_store = SessionStore(store, RETRIEVAL_MODE)
    try:
        st.session_state.agent = make_agent(store=st.session_state.session_store)
    except Exception as e:  # usually a missing API key
        st.error(f"Could not start the agent: {e}\n\nAdd GEMINI_API_KEY to `.env` (local) or to the app's "
                 "secrets (Streamlit Cloud). See README.md.")
        st.stop()
    st.session_state.history = []  # (role, text, citations, trace)
    st.session_state.asked = 0

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Your documents")
    if DEMO:
        st.info("Public demo: it searches the four fictional sample documents below. "
                f"Run it locally to use your own files ([code]({REPO_URL})).")
    else:
        uploads = st.file_uploader("Add PDFs, .md or .txt", type=["pdf", "md", "txt"], accept_multiple_files=True)
        if uploads and st.button("Ingest uploaded files"):
            import tempfile
            with tempfile.TemporaryDirectory() as tmp, st.spinner("Chunking and embedding..."):
                for f in uploads:
                    (Path(tmp) / f.name).write_bytes(f.getvalue())
                n = ingest(Path(tmp), store)
            st.success(f"Added {n} chunks")
    sources = store.sources()
    st.caption(f"{store.count()} chunks from {len(sources)} file(s)")
    for name, n in sources.items():
        st.text(f"• {name} ({n})")

    st.header("Search")
    modes = list(RETRIEVAL_MODES)[::-1]  # best first
    st.session_state.session_store.mode = st.selectbox(
        "Retrieval mode", modes, index=modes.index(st.session_state.session_store.mode),
        format_func=MODE_LABELS.get,
        help="Try the same question in different modes and compare the agent steps.")
    show_trace = st.toggle("Show agent steps", value=True)
    if st.button("New conversation"):
        st.session_state.agent.reset()
        st.session_state.history = []
        st.rerun()


def render_extras(citations, trace):
    if citations:
        with st.expander(f"Sources ({len(citations)})"):
            for c in citations:
                st.markdown(f"**[{c.number}] {c.title}**")
                for q in c.quotes[:3]:
                    st.caption(f"“{q.strip()}”")
    if show_trace and trace:
        with st.expander("Agent steps"):
            for e in trace:
                if e["type"] == "thinking":
                    st.caption(f"💭 {e['text']}")
                elif e["type"] == "tool_call":
                    st.code(f"{e['name']}({e['input']})", language="python")
                elif e["type"] == "search":
                    st.caption(", ".join(f"{h['source']} p.{h['page']} ({h['score']:.2f})" for h in e["hits"]))


# ------------------------------------------------------------------- chat
st.title("📚 Ask your documents")
st.caption("An AI agent that searches your documents with hybrid search (keywords + vectors + re-ranking) "
           f"and answers with citations. [Source code and eval results]({REPO_URL})")

for role, text, cits, trace in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)
        if role == "assistant":
            render_extras(cits, trace)

question = st.chat_input("Ask a question about your documents")
if not st.session_state.history:
    st.write("Try one of these:")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, use_container_width=True):
            question = example

if question:
    if DEMO and st.session_state.asked >= DEMO_MAX_QUESTIONS:
        st.warning(f"This public demo allows {DEMO_MAX_QUESTIONS} questions per visit to stay within the free API "
                   f"quota. Clone the [repo]({REPO_URL}) to run it with your own key.")
        st.stop()
    st.session_state.asked += 1
    st.session_state.history.append(("user", question, [], []))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=False)

        def on_event(e):
            if e["type"] == "tool_call":
                status.update(label=f"Calling {e['name']}: {e['input'].get('query', '')}")

        try:
            ans = st.session_state.agent.ask(question, on_event=on_event)
        except Exception as e:
            status.update(label="Error", state="error")
            busy = any(code in str(e) for code in ("429", "RESOURCE_EXHAUSTED", "503"))
            st.error("The model's free quota is used up or it is busy right now. Please try again later."
                     if busy else f"Something went wrong: {e}")
            st.session_state.history.pop()
            st.stop()
        status.update(label=f"Done ({ans.input_tokens + ans.output_tokens} tokens)", state="complete")
        st.markdown(ans.text)
        render_extras(ans.citations, ans.trace)
    st.session_state.history.append(("assistant", ans.text, ans.citations, ans.trace))
