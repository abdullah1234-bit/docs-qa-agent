"""docs_qa: a small, framework-free RAG agent (Gemini or Claude) with hybrid search."""
import sqlite3
import sys

# Chroma needs SQLite 3.35 or newer. Some hosts (Streamlit Community Cloud has
# been one) ship an older system SQLite. If so, swap in the pysqlite3-binary
# package, which bundles a recent SQLite. Has no effect on a normal machine.
if sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        import pysqlite3  # type: ignore

        sys.modules["sqlite3"] = pysqlite3
    except ImportError:
        pass
