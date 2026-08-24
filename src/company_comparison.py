from __future__ import annotations

from .rag_pipeline import run_rag


def compare_companies(
    companies: list[str],
    store,
    embedding_model: str,
    llm,
    top_k: int = 8,
    reranking: bool = False,
    reranker_model: str = "",
    rerank_top_k: int = 5,
):
    question = (
        "Compare the selected companies on revenue growth, profitability, "
        "operating margin, free cash flow, debt, cash, R&D, key business "
        "segments, risks, and management outlook. Use only the uploaded "
        "documents and cite each important claim."
    )
    return run_rag(
        question,
        store,
        embedding_model,
        llm,
        top_k=top_k,
        reranking=reranking,
        reranker_model=reranker_model,
        rerank_top_k=rerank_top_k,
        companies=companies,
    )
