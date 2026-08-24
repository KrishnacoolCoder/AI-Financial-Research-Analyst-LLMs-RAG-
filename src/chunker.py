from __future__ import annotations

import re
from typing import Any


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


def _word_chunks(words: list[str], size: int, overlap: int) -> list[str]:
    if size <= overlap:
        raise ValueError("Chunk size must be greater than overlap.")
    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """
    Approximate 700-token chunks with word counts. We first preserve paragraph
    boundaries, then merge paragraphs until the target size is reached.
    Oversized paragraphs are split with sentence-aware-ish word windows.
    """
    output = []

    for page in pages:
        paragraphs = _split_paragraphs(page["text"])
        current: list[str] = []
        current_words = 0
        page_chunks: list[str] = []

        for para in paragraphs:
            p_words = para.split()
            if len(p_words) > chunk_size:
                if current:
                    page_chunks.append(" ".join(current))
                    current, current_words = [], 0
                page_chunks.extend(_word_chunks(p_words, chunk_size, overlap))
                continue

            if current_words + len(p_words) <= chunk_size:
                current.append(para)
                current_words += len(p_words)
            else:
                page_chunks.append("\n\n".join(current))
                overlap_words = " ".join(" ".join(current).split()[-overlap:])
                current = [overlap_words, para] if overlap_words else [para]
                current_words = len(overlap_words.split()) + len(p_words)

        if current:
            page_chunks.append("\n\n".join(current))

        for idx, text in enumerate(page_chunks, start=1):
            clean = text.strip()
            if not clean:
                continue
            company = page["company"]
            year = page.get("reporting_year") or "unknown"
            doc_type = page["document_type"].replace(" ", "_").lower()
            chunk_id = f"{company}_{doc_type}_{year}_p{page['page']}_c{idx:02d}"
            output.append(
                {
                    "chunk_id": chunk_id,
                    "text": clean,
                    "company": company,
                    "document": page["document"],
                    "document_type": page["document_type"],
                    "page": page["page"],
                    "reporting_year": page.get("reporting_year"),
                }
            )
    return output
