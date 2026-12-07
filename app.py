"""Streamlit UI:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from docs_qa.agent import make_agent
from docs_qa.store import VectorStore
from ingest import ingest

st.set_page_config(page_title="Docs Q&A agent", page_icon="📚")


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore()


store = get_store()
if "agent" not in st.session_state:
    st.session_state.agent = make_agent(store=store)
    st.session_state.history = []  # (role, text, citations, trace)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Your documents")
    uploads = st.file_uploader("Add PDFs, .md or .txt", type=["pdf", "md", "txt"], accept_multiple_files=True)
    if uploads and st.button("Ingest uploaded files"):
        with tempfile.TemporaryDirectory() as tmp, st.spinner("Chunking and embedding..."):
            for f in uploads:
                (Path(tmp) / f.name).write_bytes(f.getvalue())
            n = ingest(Path(tmp), store)
        st.success(f"Added {n} chunks")
    sources = store.sources()
    st.caption(f"{store.count()} chunks from {len(sources)} file(s)")
    for name, n in sources.items():
        st.text(f"• {name} ({n})")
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
for role, text, cits, trace in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)
        if role == "assistant":
            render_extras(cits, trace)

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.history.append(("user", question, [], []))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=False)
        def on_event(e):
            if e["type"] == "tool_call":
                status.update(label=f"Calling {e['name']}: {e['input'].get('query', '')}")
        ans = st.session_state.agent.ask(question, on_event=on_event)
        status.update(label=f"Done ({ans.input_tokens + ans.output_tokens} tokens)", state="complete")
        st.markdown(ans.text)
        render_extras(ans.citations, ans.trace)
    st.session_state.history.append(("assistant", ans.text, ans.citations, ans.trace))
