"""Load every PDF / markdown / text file in a folder into the vector store.

    python ingest.py sample_docs          # ingest a folder
    python ingest.py ~/Documents/notes --reset   # wipe the store first
"""
import argparse
import time
from pathlib import Path

from docs_qa.chunking import chunk_pages
from docs_qa.loaders import find_files, load_file
from docs_qa.store import VectorStore


def ingest(folder: Path, store: VectorStore) -> int:
    total = 0
    for path in find_files(folder):
        t = time.time()
        pages = load_file(path)
        chunks = chunk_pages(pages)
        store.delete_source(path.name)  # re-ingesting a file replaces its old chunks
        store.add(chunks)
        total += len(chunks)
        print(f"  {path.name}: {len(pages)} page(s) -> {len(chunks)} chunks ({time.time() - t:.1f}s)")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--reset", action="store_true", help="delete everything already in the store")
    args = ap.parse_args()

    store = VectorStore()
    if args.reset:
        store.client.delete_collection(store.col.name)
        store = VectorStore()
    print(f"Ingesting {args.folder} ...")
    n = ingest(args.folder, store)
    print(f"Done: {n} chunks added. Store now holds {store.count()} chunks from {len(store.sources())} file(s).")
