from __future__ import annotations

from typing import Any

from .citations import add_source_ids, validate_citations
from .llm import LLMClient
from .reranker import rerank
from .retriever import retrieve


INSUFFICIENT_EVIDENCE = "I could not find sufficient evidence in the uploaded documents."

SYSTEM_PROMPT = """You are an AI financial research assistant.
Answer ONLY from the supplied financial-document context.

Rules:
1. Do not invent financial facts, numbers, dates, or management statements.
2. If the context is insufficient, say exactly:
   "I could not find sufficient evidence in the uploaded documents."
3. Cite important factual claims using [S1], [S2], etc. Only use source IDs
   that actually appear in DOCUMENT CONTEXT.
4. Preserve units and reporting periods when mentioning numbers.
5. Clearly distinguish reported facts from interpretation.
6. For comparisons, keep evidence for each company separate.
7. Do not use outside knowledge, even if you know the company.
8. Prefer a small number of precise citations over repeating the same citation.
"""


def build_context(sources: list[dict]) -> str:
    blocks = []
    for item in sources:
        blocks.append(
            f"{item['source_id']} | {item['company']} | {item['document']} | "
            f"page {item['page']}\n{item['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def run_rag(
    question: str,
    store,
    embedding_model: str,
    llm: LLMClient,
    top_k: int = 8,
    reranking: bool = False,
    reranker_model: str = "",
    rerank_top_k: int = 5,
    companies: list[str] | None = None,
    history: list[dict] | None = None,
) -> dict[str, Any]:
    if not question.strip():
        return {"answer": "Please enter a question.", "sources": [], "audit": {}}

    retrieved = retrieve(
        question, store, embedding_model, top_k=top_k, companies=companies
    )

    if not retrieved:
        return {
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
            "audit": {
                "retrieved_count": 0,
                "citation_count": 0,
                "citation_coverage": 0.0,
                "has_invalid_citations": False,
            },
        }

    if reranking:
        retrieved = rerank(
            question,
            retrieved,
            reranker_model,
            top_k=min(rerank_top_k, len(retrieved)),
        )

    sources = add_source_ids(retrieved)
    context = build_context(sources)

    recent_history = history[-6:] if history else []
    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in recent_history
    )

    user_prompt = f"""RECENT CONVERSATION:
{history_text or "(none)"}

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

Return a concise, useful research answer. Cite factual claims with [S1], [S2], etc.
Never invent a source ID."""
    answer = llm.generate(SYSTEM_PROMPT, user_prompt)

    audit = validate_citations(answer, sources)
    audit["retrieved_count"] = len(sources)
    audit["reranking"] = reranking

    return {"answer": answer, "sources": sources, "audit": audit}
