from __future__ import annotations

from typing import Any

from .embeddings import embed_query
from .vector_store import FAISSStore


def retrieve(
    query: str,
    store: FAISSStore,
    embedding_model: str,
    top_k: int = 8,
    companies: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not store.is_ready:
        return []

    embedding = embed_query(query, embedding_model)

    # When filtering by company, search the full index first so a relevant
    # company is not accidentally excluded just because another company's
    # chunks scored higher globally.
    candidate_k = store.index.ntotal if companies else max(top_k * 3, top_k)
    results = store.search(embedding, k=candidate_k)

    if companies:
        allowed = {c.upper() for c in companies}
        results = [r for r in results if r["company"].upper() in allowed]

    return results[:top_k]
