from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import (  # noqa: E402
    DOCUMENTS_PATH, EMBEDDING_MODEL, MAX_PDF_MB, METADATA_PATH, RAW_DIR,
    VECTOR_DIR, FAISS_INDEX_PATH, CHUNK_SIZE, CHUNK_OVERLAP
)
from src.pdf_loader import extract_pdf  # noqa: E402
from src.chunker import chunk_pages  # noqa: E402
from src.embeddings import embed_texts  # noqa: E402
from src.vector_store import FAISSStore  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Index financial PDFs.")
    parser.add_argument("--company", required=True)
    parser.add_argument("--document-type", default="Annual Report")
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--path", default=str(RAW_DIR))
    args = parser.parse_args()

    paths = [Path(args.path)] if Path(args.path).is_file() else list(Path(args.path).glob("*.pdf"))
    if not paths:
        print("No PDF files found.")
        return

    all_chunks = []
    documents = []
    for path in paths:
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_PDF_MB:
            print(f"Skipping {path.name}: exceeds {MAX_PDF_MB} MB.")
            continue
        pages = extract_pdf(path, args.company, args.document_type, args.year)
        chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
        all_chunks.extend(chunks)
        documents.append({
            "company": args.company.upper(),
            "document": path.name,
            "document_type": args.document_type,
            "pages": len(pages),
            "chunks": len(chunks),
            "indexed": True,
        })

    if not all_chunks:
        print("No chunks were created.")
        return

    embeddings = embed_texts([c["text"] for c in all_chunks], EMBEDDING_MODEL)
    store = FAISSStore(FAISS_INDEX_PATH, METADATA_PATH)
    store.add(embeddings, all_chunks)

    existing = []
    if DOCUMENTS_PATH.exists():
        try:
            existing = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing.extend(documents)
    DOCUMENTS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Indexed {len(all_chunks)} chunks from {len(documents)} document(s).")


if __name__ == "__main__":
    main()
