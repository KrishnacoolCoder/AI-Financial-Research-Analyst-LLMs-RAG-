from __future__ import annotations

import re
from pathlib import Path
from typing import Any
import fitz


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _remove_repeated_headers_footers(page_texts: list[str]) -> list[str]:
    if len(page_texts) < 4:
        return page_texts

    first_lines = []
    last_lines = []
    for text in page_texts:
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        if lines:
            first_lines.append(lines[0])
            last_lines.append(lines[-1])

    def repeated(lines: list[str]) -> set[str]:
        counts = {}
        for line in lines:
            if len(line) >= 5:
                counts[line] = counts.get(line, 0) + 1
        threshold = max(3, int(len(page_texts) * 0.5))
        return {line for line, count in counts.items() if count >= threshold}

    repeated_headers = repeated(first_lines)
    repeated_footers = repeated(last_lines)

    cleaned = []
    for text in page_texts:
        lines = [x.strip() for x in text.splitlines()]
        if lines and lines[0] in repeated_headers:
            lines = lines[1:]
        if lines and lines[-1] in repeated_footers:
            lines = lines[:-1]
        cleaned.append(_clean_text("\n".join(lines)))
    return cleaned


def extract_pdf(
    pdf_path: str | Path,
    company: str,
    document_type: str,
    reporting_year: int | None = None,
) -> list[dict[str, Any]]:
    path = Path(pdf_path)
    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc

    if doc.page_count == 0:
        raise ValueError("The PDF contains no pages.")

    raw_pages = [page.get_text("text") for page in doc]
    pages = _remove_repeated_headers_footers(raw_pages)

    results = []
    for page_number, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        results.append(
            {
                "text": text,
                "company": company.upper().strip(),
                "document": path.name,
                "document_type": document_type,
                "page": page_number,
                "reporting_year": reporting_year,
            }
        )
    doc.close()

    if not results:
        raise ValueError(
            "No extractable text was found. This may be a scanned/image-only PDF."
        )
    return results
