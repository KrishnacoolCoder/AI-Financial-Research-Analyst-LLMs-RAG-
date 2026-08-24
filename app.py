from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENTS_PATH, EMBEDDING_MODEL,
    FAISS_INDEX_PATH, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, MAX_PDF_MB,
    METADATA_PATH, RERANKER_MODEL, RERANK_TOP_K, TOP_K, ROOT_DIR
)
from src.chunker import chunk_pages
from src.company_comparison import compare_companies
from src.embeddings import embed_texts
from src.financial_metrics import extract_metric_candidates
from src.investment_thesis import generate_thesis
from src.llm import LLMClient
from src.pdf_loader import extract_pdf
from src.rag_pipeline import run_rag
from src.risk_analysis import analyze_risks
from src.router import route_question
from src.reranker import get_reranker
from src.retriever import retrieve
from src.reranker import rerank
from src.vector_store import FAISSStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI Financial Research Analyst", page_icon="📊", layout="wide")


# Do NOT cache the FAISSStore object. Streamlit can otherwise retain a stale
# in-memory index after an upload/clear operation.
def get_store() -> FAISSStore:
    store = FAISSStore(FAISS_INDEX_PATH, METADATA_PATH)
    store.load()
    return store


@st.cache_resource
def get_llm():
    return LLMClient(LLM_API_KEY, LLM_BASE_URL, LLM_MODEL)


@st.cache_resource
def warm_reranker(model_name: str):
    return get_reranker(model_name)


def load_documents():
    if not DOCUMENTS_PATH.exists():
        return []
    try:
        return json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_documents(items):
    DOCUMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCUMENTS_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]


def add_uploaded_pdf(uploaded_file, company, document_type, year):
    if uploaded_file.size > MAX_PDF_MB * 1024 * 1024:
        raise ValueError(f"{uploaded_file.name} exceeds the {MAX_PDF_MB} MB limit.")
    if not uploaded_file.name.lower().endswith(".pdf"):
        raise ValueError("Only PDF uploads are supported.")

    company = company.strip().upper()
    if not company:
        raise ValueError("Company/ticker cannot be empty.")

    file_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(file_bytes).hexdigest()[:10]
    filename = f"{digest}_{safe_filename(uploaded_file.name)}"

    raw_path = ROOT_DIR / "data" / "raw" / filename
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(file_bytes)

    pages = extract_pdf(raw_path, company, document_type, year)
    chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
    if not chunks:
        raise ValueError("No chunks could be created from this document.")

    embeddings = embed_texts([c["text"] for c in chunks], EMBEDDING_MODEL)

    # Load the CURRENT persisted index before adding.
    store = get_store()
    store.add(embeddings, chunks)

    # Immediately verify that the saved index can be reloaded.
    verification = FAISSStore(FAISS_INDEX_PATH, METADATA_PATH)
    if not verification.load() or not verification.is_ready:
        raise RuntimeError(
            "Vectors were created, but the saved FAISS index could not be "
            "reloaded. Check data/vector_store permissions."
        )

    docs = load_documents()
    identity = (company, uploaded_file.name, int(year), document_type)
    docs = [
        d for d in docs
        if (d.get("company"), d.get("document"), d.get("year"), d.get("document_type")) != identity
    ]
    docs.append({
        "company": company,
        "document": uploaded_file.name,
        "stored_file": filename,
        "document_type": document_type,
        "year": int(year),
        "pages": len(pages),
        "chunks": len(chunks),
        "indexed": True,
    })
    save_documents(docs)

    return len(pages), len(chunks), verification.index.ntotal


def show_index_status():
    store = get_store()
    docs = load_documents()

    if store.is_ready:
        companies = sorted({m.get("company", "?") for m in store.metadata})
        st.sidebar.success(
            f"FAISS READY\n\nVectors: {store.index.ntotal}\n\n"
            f"Companies: {', '.join(companies)}"
        )
    else:
        st.sidebar.warning(
            "FAISS NOT READY\n\nUpload a PDF and click 'Index uploaded PDFs'."
        )

    if docs:
        st.sidebar.caption(
            f"Indexed documents: {len(docs)} · "
            f"Index path: data/vector_store/index.faiss"
        )


def show_sources(sources, audit=None):
    if not sources:
        return

    st.markdown("#### Sources")
    if audit:
        c1, c2, c3 = st.columns(3)
        c1.metric("Evidence sources", len(sources))
        c2.metric("Citations used", audit.get("citation_count", 0))
        c3.metric("Citation coverage", f"{audit.get('citation_coverage', 0):.0%}")

        if audit.get("has_invalid_citations"):
            st.warning(
                "The model produced a citation ID that was not present in the "
                "retrieved source list. Treat those claims as unverified."
            )

    for source in sources:
        citation = (
            f"{source['source_id']} · {source['company']} · "
            f"{source['document']} · p. {source['page']}"
        )
        with st.expander(citation):
            details = f"Similarity: {source.get('score', 0):.3f}"
            if "rerank_score" in source:
                details += f" · Rerank: {source['rerank_score']:.3f}"
            st.caption(details)
            st.write(source["text"])


def sidebar():
    st.sidebar.title("📚 Document workspace")
    st.sidebar.caption("Local RAG financial research terminal")

    company = st.sidebar.text_input("Company / ticker", value="SAMPLECO").strip().upper()
    document_type = st.sidebar.selectbox(
        "Document type",
        ["Annual Report", "10-K", "10-Q", "Earnings Call Transcript", "Investor Presentation"],
    )
    year = st.sidebar.number_input("Reporting year", min_value=1990, max_value=2100, value=2024)

    uploaded = st.sidebar.file_uploader(
        "Upload PDF", type=["pdf"], accept_multiple_files=True,
        help=f"Maximum {MAX_PDF_MB} MB per PDF."
    )

    if st.sidebar.button("Index uploaded PDFs", use_container_width=True):
        if not uploaded:
            st.sidebar.warning("Choose at least one PDF.")
        else:
            for file in uploaded:
                try:
                    pages, chunks, total = add_uploaded_pdf(file, company, document_type, int(year))
                    st.sidebar.success(
                        f"✅ Indexed {file.name}\n\n"
                        f"Pages: {pages} · Chunks: {chunks} · FAISS vectors: {total}"
                    )
                except Exception as exc:
                    logger.exception("Indexing error")
                    st.sidebar.error(f"❌ {file.name}: {exc}")

    top_k = st.sidebar.slider("Retrieval K", 3, 15, TOP_K)
    reranking = st.sidebar.checkbox("Reranking ON/OFF", value=False)

    if reranking:
        try:
            warm_reranker(RERANKER_MODEL)
        except Exception as exc:
            st.sidebar.warning(f"Reranker unavailable: {exc}")
            reranking = False

    if st.sidebar.button("Clear index", use_container_width=True):
        store = get_store()
        store.clear()
        if DOCUMENTS_PATH.exists():
            DOCUMENTS_PATH.unlink()
        st.sidebar.success("Index cleared.")
        st.rerun()

    st.sidebar.divider()
    st.sidebar.caption(f"Embedding: `{EMBEDDING_MODEL}`")
    st.sidebar.caption(f"LLM: `{LLM_MODEL}`")
    show_index_status()
    return company, top_k, reranking


def chat_tab(company, top_k, reranking):
    st.subheader("Research Chat")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                show_sources(msg["sources"], msg.get("audit"))

    question = st.chat_input("Ask a financial research question…")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    store = get_store()

    audit = {}

    if not store.is_ready:
        answer = (
            "I could not find sufficient evidence in the uploaded documents.\n\n"
            "**The FAISS index is not ready.** Upload a PDF and click "
            "**Index uploaded PDFs** first."
        )
        sources = []
    else:
        indexed_companies = sorted(
            {m.get("company", "").upper() for m in store.metadata if m.get("company")}
        )

        if company and company not in indexed_companies:
            answer = (
                f"**No indexed documents found for `{company}`.**\n\n"
                f"Currently indexed companies: {', '.join(indexed_companies)}.\n\n"
                "Change the Company / ticker to one of these companies, or "
                "upload and index another document."
            )
            sources = []
        else:
            route = route_question(question)
            try:
                result = run_rag(
                    question, store, EMBEDDING_MODEL, get_llm(),
                    top_k=top_k, reranking=reranking,
                    reranker_model=RERANKER_MODEL, rerank_top_k=RERANK_TOP_K,
                    companies=[company] if company else None,
                    history=st.session_state.messages,
                )
                answer, sources = result["answer"], result["sources"]
                audit = result.get("audit", {})
                answer = f"**Workflow:** `{route}`\n\n{answer}"
            except Exception as exc:
                logger.exception("RAG error")
                answer = f"Unable to answer because the LLM request failed: {exc}"
                sources = []

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "audit": audit}
    )
    with st.chat_message("assistant"):
        st.markdown(answer)
        show_sources(sources, audit)


def comparison_tab(company, top_k, reranking):
    st.subheader("Company Comparison")
    docs = load_documents()
    companies = sorted({d["company"] for d in docs})
    selected = st.multiselect("Select companies", companies, default=companies[:2])
    if len(selected) < 2:
        st.info("Index documents for at least two companies.")
        return
    if st.button("Run comparison"):
        try:
            result = compare_companies(
                selected, get_store(), EMBEDDING_MODEL, get_llm(),
                top_k=top_k, reranking=reranking,
                reranker_model=RERANKER_MODEL, rerank_top_k=RERANK_TOP_K,
            )
            st.markdown(result["answer"])
            show_sources(result["sources"])
        except Exception as exc:
            st.error(str(exc))


def metrics_tab(company, top_k, reranking):
    st.subheader("Financial Metrics")
    question = st.text_input("Metric question", value=f"What was {company}'s revenue and operating margin?")
    if st.button("Extract metric candidates"):
        store = get_store()
        if not store.is_ready:
            st.warning("Index documents first.")
            return
        results = retrieve(question, store, EMBEDDING_MODEL, top_k=top_k, companies=[company])
        if reranking:
            results = rerank(question, results, RERANKER_MODEL, RERANK_TOP_K)
        candidates = extract_metric_candidates(question, results)
        if not candidates:
            st.info("Not found / uncertain. Inspect the retrieved source chunks.")
            show_sources(results)
            return
        df = pd.DataFrame(candidates)
        st.dataframe(df, use_container_width=True, hide_index=True)
        numeric = pd.to_numeric(df["value"].str.replace(r"[$(),]", "", regex=True), errors="coerce")
        chart_df = df.assign(value_numeric=numeric).dropna(subset=["value_numeric"])
        if not chart_df.empty:
            fig = px.bar(chart_df, x="metric", y="value_numeric", color="company", title="Extracted metric candidates")
            st.plotly_chart(fig, use_container_width=True)
        st.caption("These are conservative candidates, not verified financial facts. Confirm against the cited source page.")


def thesis_tab(company, top_k, reranking):
    st.subheader("Investment Thesis")
    if st.button("Generate research synthesis"):
        try:
            result = generate_thesis(
                company, get_store(), EMBEDDING_MODEL, get_llm(),
                top_k=top_k, reranking=reranking,
                reranker_model=RERANKER_MODEL, rerank_top_k=RERANK_TOP_K,
            )
            st.info("Research synthesis, not financial advice.")
            st.markdown(result["answer"])
            show_sources(result["sources"])
        except Exception as exc:
            st.error(str(exc))


def risk_tab(company, top_k, reranking):
    st.subheader("Risk Analysis")
    if st.button("Analyze documented risks"):
        try:
            result = analyze_risks(
                company, get_store(), EMBEDDING_MODEL, get_llm(),
                top_k=top_k, reranking=reranking,
                reranker_model=RERANKER_MODEL, rerank_top_k=RERANK_TOP_K,
            )
            st.markdown(result["answer"])
            show_sources(result["sources"])
        except Exception as exc:
            st.error(str(exc))


def library_tab():
    st.subheader("Document Library / Index Status")
    docs = load_documents()
    store = get_store()

    if not docs and not store.is_ready:
        st.info("No documents indexed yet.")
        return

    if docs:
        st.dataframe(pd.DataFrame(docs), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    c1.metric("Documents", len(docs))
    c2.metric("Indexed vectors", int(store.index.ntotal) if store.is_ready else 0)

    if store.is_ready:
        st.success(f"FAISS is ready. {store.index.ntotal} vectors loaded from disk.")
    else:
        st.error("FAISS index is not available on disk.")


def evaluation_tab():
    st.subheader("RAG Evaluation")
    st.caption(
        "Measures retrieval against the included question set. This is an "
        "engineering diagnostic, not a claim of model correctness."
    )

    if st.button("Run retrieval evaluation"):
        try:
            from scripts.evaluate_rag import evaluate_index
            report = evaluate_index()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Questions", report["num_questions"])
            c2.metric("Recall@5", f"{report['recall_at_5']:.1%}")
            c3.metric("Recall@10", f"{report['recall_at_10']:.1%}")
            c4.metric("MRR", f"{report['mrr']:.3f}")

            st.write(
                f"Average top-10 similarity: **{report['average_similarity']:.4f}**"
            )
            st.dataframe(
                pd.DataFrame(report["rows"]),
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")



def main():
    company, top_k, reranking = sidebar()

    st.title("📊 AI Financial Research Analyst")
    st.caption("RAG-based research over your uploaded financial documents — grounded answers, source pages, comparisons, metrics, thesis and risks.")

    tabs = st.tabs([
        "Research Chat", "Company Comparison", "Financial Metrics",
        "Investment Thesis", "Risk Analysis", "Document Library", "Evaluation"
    ])

    with tabs[0]:
        chat_tab(company, top_k, reranking)
    with tabs[1]:
        comparison_tab(company, top_k, reranking)
    with tabs[2]:
        metrics_tab(company, top_k, reranking)
    with tabs[3]:
        thesis_tab(company, top_k, reranking)
    with tabs[4]:
        risk_tab(company, top_k, reranking)
    with tabs[5]:
        library_tab()
    with tabs[6]:
        evaluation_tab()


if __name__ == "__main__":
    main()
