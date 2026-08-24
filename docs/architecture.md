# Architecture — AI Financial Research Analyst

## High-level flow

```mermaid
flowchart TD
    A[PDF Upload] --> B[PyMuPDF Parser]
    B --> C[Page Text + Metadata]
    C --> D[Paragraph-aware Chunking]
    D --> E[Sentence-Transformer Embeddings]
    E --> F[FAISS Index]
    F --> G[Semantic Retriever]
    G --> H{Optional Reranker}
    H --> I[Top Evidence Chunks]
    I --> J[LLM]
    J --> K[Cited Answer]
```

## Why each component exists

- **PyMuPDF:** reliable local PDF text extraction with page numbers.
- **Chunking:** LLMs cannot receive an entire annual report at once. Smaller chunks let semantic search find the relevant evidence.
- **Embeddings:** convert text into vectors so semantically similar questions and passages are close in vector space.
- **FAISS:** a lightweight local vector index. It is fast, easy to persist, and ideal for a student-scale portfolio project.
- **Metadata:** company, document, page, type, year, and chunk ID travel with each vector so answers can be cited.
- **Reranking:** a cross-encoder reads the query and candidate passage together. It is slower than vector search but often improves the ordering of the final evidence.
- **LLM:** synthesizes only the retrieved evidence into a readable answer.
- **Citations:** source IDs are assigned before the prompt is sent to the LLM and map back to real document/page metadata.

## Hallucination reduction

The system uses four practical controls:

1. Retrieval is restricted to uploaded documents.
2. The prompt explicitly forbids unsupported facts and numbers.
3. Insufficient retrieval returns an evidence-not-found response.
4. Every source shown to the user includes document and page metadata.

This reduces hallucination but does not mathematically guarantee correctness. Financial outputs should still be verified against the source documents.

## Lightweight agentic routing

`src/router.py` is intentionally simple. It classifies a request into retrieval, metric, comparison, thesis, or risk workflows using transparent rules. This demonstrates the idea of an agentic router without introducing a multi-agent framework.

## Persistence

FAISS vectors are stored in `data/vector_store/index.faiss` and the vector-to-metadata mapping in `metadata.json`. The document inventory is stored in `data/processed/documents.json`.

## Design trade-offs

This project intentionally avoids Kubernetes, microservices, cloud vector databases, complex memory systems, and heavy agent frameworks. The goal is a reproducible local system that demonstrates the core engineering ideas clearly.


## Retrieval evaluation

The project includes a page-grounded benchmark. Each test question points to one or more pages expected to contain the answer. Retrieval is measured using Recall@5, Recall@10 and MRR. This separates retrieval quality from LLM generation quality.

## Citation quality control

Multiple chunks from the same company/document/page are consolidated before source IDs are assigned. The final answer is audited for:

- valid source IDs
- invalid source IDs
- citation count
- line-level citation coverage

These checks make the final response easier to audit and demonstrate an engineering approach to grounding.
