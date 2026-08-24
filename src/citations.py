from __future__ import annotations

import re
from collections import OrderedDict
from typing import Iterable


def format_citation(item: dict) -> str:
    return f"[{item['company']} | {item['document']} | p. {item['page']}]"


def _source_key(item: dict) -> tuple:
    """One visible citation per company/document/page."""
    return (
        str(item.get("company", "")).upper(),
        str(item.get("document", "")),
        int(item.get("page", 0)),
    )


def consolidate_sources(results: list[dict], max_chars_per_source: int = 7000) -> list[dict]:
    """
    Merge multiple retrieved chunks from the same document page into one source.
    This prevents a page from appearing repeatedly as S1/S2/S3 while retaining
    the evidence from all relevant chunks on that page.
    """
    groups: OrderedDict[tuple, dict] = OrderedDict()

    for item in results:
        key = _source_key(item)
        if key not in groups:
            copy = dict(item)
            copy["_texts"] = [item.get("text", "").strip()]
            groups[key] = copy
        else:
            existing = groups[key]
            text = item.get("text", "").strip()
            if text and text not in existing["_texts"]:
                existing["_texts"].append(text)

            # Keep the strongest retrieval/reranking score.
            existing["score"] = max(
                float(existing.get("score", float("-inf"))),
                float(item.get("score", float("-inf"))),
            )
            if "rerank_score" in item:
                existing["rerank_score"] = max(
                    float(existing.get("rerank_score", float("-inf"))),
                    float(item["rerank_score"]),
                )

    output = []
    for item in groups.values():
        item["text"] = "\n\n[...]\n\n".join(item.pop("_texts"))[:max_chars_per_source]
        output.append(item)

    return output


def add_source_ids(results: list[dict]) -> list[dict]:
    consolidated = consolidate_sources(results)
    output = []
    for idx, item in enumerate(consolidated, start=1):
        copy = dict(item)
        copy["source_id"] = f"S{idx}"
        output.append(copy)
    return output


def extract_source_ids(answer: str) -> list[str]:
    """Return unique, ordered [S1], [S2] references found in an answer."""
    found = re.findall(r"\[(S\d+)\]", answer or "", flags=re.I)
    seen = set()
    ordered = []
    for source_id in found:
        source_id = source_id.upper()
        if source_id not in seen:
            seen.add(source_id)
            ordered.append(source_id)
    return ordered


def validate_citations(answer: str, sources: list[dict]) -> dict:
    cited = extract_source_ids(answer)
    valid_ids = {s["source_id"] for s in sources}
    valid = [sid for sid in cited if sid in valid_ids]
    invalid = [sid for sid in cited if sid not in valid_ids]

    claim_like_lines = [
        line.strip()
        for line in (answer or "").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    cited_lines = sum(
        1 for line in claim_like_lines if re.search(r"\[S\d+\]", line, re.I)
    )

    return {
        "cited_source_ids": cited,
        "valid_source_ids": valid,
        "invalid_source_ids": invalid,
        "citation_count": len(valid),
        "has_invalid_citations": bool(invalid),
        "citation_coverage": (
            cited_lines / len(claim_like_lines) if claim_like_lines else 0.0
        ),
    }


def citation_for_source_id(source_id: str, sources: list[dict]) -> str | None:
    match = re.fullmatch(r"S(\d+)", source_id.strip().upper())
    if not match:
        return None
    idx = int(match.group(1)) - 1
    if 0 <= idx < len(sources):
        return format_citation(sources[idx])
    return None
