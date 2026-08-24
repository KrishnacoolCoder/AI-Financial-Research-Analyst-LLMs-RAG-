from __future__ import annotations

from functools import lru_cache
from sentence_transformers import CrossEncoder


@lru_cache(maxsize=2)
def get_reranker(model_name: str):
    return CrossEncoder(model_name)


def rerank(query: str, results: list[dict], model_name: str, top_k: int = 5):
    if not results:
        return []
    model = get_reranker(model_name)
    pairs = [(query, item["text"]) for item in results]
    scores = model.predict(pairs, show_progress_bar=False)
    ranked = []
    for item, score in zip(results, scores):
        copy = dict(item)
        copy["rerank_score"] = float(score)
        ranked.append(copy)
    ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]
