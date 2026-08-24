from __future__ import annotations

import re
from typing import Any


METRICS = [
    "Revenue",
    "Revenue growth",
    "Gross profit",
    "Operating income",
    "Operating margin",
    "Net income",
    "EPS",
    "Free cash flow",
    "Total assets",
    "Total debt",
    "Cash",
    "R&D expense",
    "CapEx",
]


def metric_search_terms(metric: str) -> list[str]:
    mapping = {
        "Revenue": ["revenue", "total revenue", "net sales"],
        "Revenue growth": ["revenue growth", "sales growth"],
        "Gross profit": ["gross profit"],
        "Operating income": ["operating income", "income from operations"],
        "Operating margin": ["operating margin"],
        "Net income": ["net income", "net earnings"],
        "EPS": ["earnings per share", "diluted earnings per share"],
        "Free cash flow": ["free cash flow"],
        "Total assets": ["total assets"],
        "Total debt": ["total debt", "long-term debt", "debt"],
        "Cash": ["cash and cash equivalents", "cash"],
        "R&D expense": ["research and development", "research & development"],
        "CapEx": ["capital expenditures", "capital expenditure", "capex"],
    }
    return mapping.get(metric, [metric.lower()])


def extract_metric_candidates(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Conservative regex-based extraction. It intentionally returns candidates,
    not guaranteed facts. The UI labels these as candidates and keeps sources.
    """
    q = question.lower()
    requested = [m for m in METRICS if m.lower() in q]
    if not requested:
        requested = METRICS

    candidates = []
    number = r"(?P<value>\$?\(?-?\d[\d,]*(?:\.\d+)?\)?)(?:\s*)(?P<unit>million|billion|%)?"
    for metric in requested:
        terms = metric_search_terms(metric)
        for chunk in retrieved_chunks:
            lower = chunk["text"].lower()
            if not any(term.lower() in lower for term in terms):
                continue
            for term in terms:
                pattern = rf"{re.escape(term)}.{{0,180}}?{number}"
                match = re.search(pattern, chunk["text"], re.I | re.S)
                if not match:
                    continue
                candidates.append(
                    {
                        "company": chunk["company"],
                        "metric": metric,
                        "year": chunk.get("reporting_year") or "uncertain",
                        "value": match.group("value"),
                        "unit": match.group("unit") or "unspecified",
                        "source": chunk["document"],
                        "page": chunk["page"],
                        "confidence": "candidate / verify",
                    }
                )
                break
    return candidates
