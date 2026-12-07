"""All tunable settings live here so you can experiment in one place."""
import os
from pathlib import Path

# Load a local .env file if present (tiny parser, no extra dependency).
_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

# --- Which model provider runs the agent ---
PROVIDER = os.getenv("DOCS_QA_PROVIDER", "gemini").lower()  # "gemini" or "claude"
MAX_AGENT_STEPS = 8  # safety cap: how many model calls one question may use

# --- Gemini (default: has a free tier via Google AI Studio) ---
GEMINI_MODEL = os.getenv("DOCS_QA_GEMINI_MODEL", "gemini-3.5-flash")

# --- Claude ---
CLAUDE_MODEL = os.getenv("DOCS_QA_CLAUDE_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("DOCS_QA_EFFORT", "medium")  # low | medium | high | xhigh | max
MAX_TOKENS = 16000

# --- Chunking ---
CHUNK_SIZE = 600      # target characters per chunk
CHUNK_OVERLAP = 100   # characters repeated between neighbouring chunks

# --- Retrieval ---
TOP_K = 5             # chunks returned per search
DB_PATH = os.getenv("DOCS_QA_DB", str(Path(__file__).resolve().parent.parent / ".chroma"))
COLLECTION = "docs"
