from __future__ import annotations

from .rag_pipeline import run_rag


def generate_thesis(
    company: str,
    store,
    embedding_model: str,
    llm,
    top_k: int = 8,
    reranking: bool = False,
    reranker_model: str = "",
    rerank_top_k: int = 5,
):
    question = """Build a research synthesis for this company with:
### Investment Thesis
3–5 evidence-backed points.
### Bull Case
2–3 points.
### Bear Case
2–3 points.
### Key Catalysts
2–4 points.
### Key Risks
2–4 points.
### What to Monitor
3–5 metrics/events.
Do not make a BUY/SELL recommendation. Clearly label this:
"Research synthesis, not financial advice."
Use citations for important claims."""
    return run_rag(
        question,
        store,
        embedding_model,
        llm,
        top_k=top_k,
        reranking=reranking,
        reranker_model=reranker_model,
        rerank_top_k=rerank_top_k,
        companies=[company],
    )
