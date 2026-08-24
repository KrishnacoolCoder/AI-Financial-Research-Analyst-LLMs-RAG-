from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import RAW_DIR, PROCESSED_DIR, VECTOR_DIR, DOCUMENTS_PATH, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, MAX_PDF_MB, FAISS_INDEX_PATH, METADATA_PATH
from src.pdf_loader import extract_pdf
from src.chunker import chunk_pages
from src.embeddings import embed_texts
from src.vector_store import FAISSStore


def main():
    store = FAISSStore(FAISS_INDEX_PATH, METADATA_PATH)
    store.clear()
    documents = []
    all_chunks = []

    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        # Filename convention: COMPANY__TYPE__YEAR.pdf
        parts = pdf.stem.split("__")
        company = parts[0] if parts else "UNKNOWN"
        doc_type = parts[1].replace("_", " ").title() if len(parts) > 1 else "Annual Report"
        year = None
        if len(parts) > 2 and parts[2].isdigit():
            year = int(parts[2])
        if pdf.stat().st_size / (1024 * 1024) > MAX_PDF_MB:
            continue
        pages = extract_pdf(pdf, company, doc_type, year)
        chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
        all_chunks.extend(chunks)
        documents.append({
            "company": company.upper(),
            "document": pdf.name,
            "document_type": doc_type,
            "pages": len(pages),
            "chunks": len(chunks),
            "indexed": True,
        })

    if all_chunks:
        embeddings = embed_texts([c["text"] for c in all_chunks], EMBEDDING_MODEL)
        store.build(embeddings, all_chunks)
    DOCUMENTS_PATH.write_text(json.dumps(documents, indent=2), encoding="utf-8")
    print(f"Rebuilt index with {len(all_chunks)} chunks.")


if __name__ == "__main__":
    main()
