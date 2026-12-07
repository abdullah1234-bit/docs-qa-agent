"""Step 1 of RAG: turn files into plain text, keeping track of where text came from.

Each loader returns a list of Page objects. For PDFs a page is a real page;
for text/markdown the whole file is one "page". Keeping the page number lets
the agent cite "handbook.pdf p.4" instead of just "handbook.pdf".
"""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class Page:
    source: str   # file name, e.g. "handbook.pdf"
    page: int     # 1-based page number (1 for text files)
    text: str


def load_file(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for i, pdf_page in enumerate(reader.pages, start=1):
            text = (pdf_page.extract_text() or "").strip()
            if text:  # scanned PDFs have no text layer; those need OCR
                pages.append(Page(path.name, i, text))
        return pages
    if suffix in {".md", ".markdown", ".txt"}:
        return [Page(path.name, 1, path.read_text(encoding="utf-8", errors="ignore"))]
    raise ValueError(f"Unsupported file type: {path}")


def find_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
