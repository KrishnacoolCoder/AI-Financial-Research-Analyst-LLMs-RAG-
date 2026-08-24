from __future__ import annotations

from .rag_pipeline import run_rag


def analyze_risks(
    company: str,
    store,
    embedding_model: str,
    llm,
    top_k: int = 8,
    reranking: bool = False,
    reranker_model: str = "",
    rerank_top_k: int = 5,
):
    question = """Identify and summarize material risks for this company.
Cover, when supported: market, credit, liquidity, regulatory, competitive,
operational, technology, and geographic risk. For each risk provide:
Risk, Evidence, Potential impact, and citations. Do not invent risks that
are not supported by the uploaded documents."""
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
