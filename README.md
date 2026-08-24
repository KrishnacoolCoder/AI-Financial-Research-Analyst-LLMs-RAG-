# AI Financial Research Analyst

A local, RAG-based financial research assistant for annual reports, 10-K/10-Q filings, earnings-call transcripts, investor presentations, and related company documents.

> **Research synthesis, not financial advice.**

## Why this project

Financial documents contain a lot of useful information, but finding the right paragraph across multiple reports is slow. This project demonstrates how a practical RAG system can turn those documents into a searchable research workspace while keeping answers grounded in document/page citations.

## Features

- PDF upload and page-level extraction
- Paragraph-aware chunking with overlap
- `BAAI/bge-small-en-v1.5` embeddings
- Persistent local FAISS vector index
- Semantic retrieval with configurable top-K
- Optional cross-encoder reranking
- Citation-grounded LLM answers
- Multi-company comparison
- Conservative financial metric candidate extraction
- Investment-thesis research synthesis
- Risk analysis
- Lightweight conversation memory
- Simple rule-based agentic router
- Streamlit dashboard
- Plotly metric visualizations
- Pytest tests
- Page-grounded retrieval evaluation with Recall@5, Recall@10, and MRR
- Citation deduplication and citation-audit diagnostics
- Windows-friendly local setup

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[PDF Parser]
    B --> C[Chunking + Metadata]
    C --> D[Embeddings]
    D --> E[FAISS]
    E --> F[Retriever]
    F --> G[Optional Reranker]
    G --> H[LLM]
    H --> I[Cited Answer]
```

See `docs/architecture.md` for the design explanation.

## Tech stack

Python 3.11+, Streamlit, PyMuPDF, pandas, NumPy, sentence-transformers, FAISS, Plotly, python-dotenv, OpenAI-compatible SDK, pytest.

## 1. Installation

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, you can still use:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Configure an LLM

Copy:

```text
.env.example
```

to:

```text
.env
```

### Hosted option

A practical OpenAI-compatible provider is Groq. Put your API key in `LLM_API_KEY`, keep the example base URL, and select the model available to your account.

### Local option

You can use an OpenAI-compatible local server such as Ollama:

```text
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2:3b
```

The RAG pipeline itself remains unchanged because the provider is abstracted in `src/llm.py`.

## 3. Run the application

From the project root:

```powershell
streamlit run app.py
```

The first use of embeddings/reranking downloads the selected open-source models from Hugging Face. After that they are cached locally.

## 4. Add documents

You can upload PDFs directly from the Streamlit sidebar.

Supported document types:

- Annual Report
- 10-K
- 10-Q
- Earnings Call Transcript
- Investor Presentation

For the CLI workflow, put PDFs into `data/raw/` and use a filename such as:

```text
MSFT__Annual_Report__2024.pdf
AMZN__Annual_Report__2024.pdf
```

Then:

```powershell
python scripts/rebuild_index.py
```

Or index a directory with a selected company:

```powershell
python scripts/ingest_documents.py --company MSFT --document-type "Annual Report" --year 2024 --path data/raw
```

Do not commit private/copyrighted documents or generated indexes.

## 5. How indexing works

For every PDF:

1. Save the uploaded file.
2. Extract page text with PyMuPDF.
3. Remove obvious repeated headers/footers where possible.
4. Preserve company, document, type, year, and page.
5. Create approximately 700-word chunks with 100-word overlap.
6. Embed every chunk.
7. Add vectors to FAISS.
8. Persist FAISS and metadata on disk.

The chunker prefers paragraph boundaries. Oversized paragraphs are split using overlapping word windows. This is a practical approximation to the requested 500–800 token target without requiring a separate tokenizer.

## 6. Retrieval and reranking

For a question:

```text
Question
   ↓
Embedding
   ↓
FAISS top 8
   ↓
optional CrossEncoder
   ↓
top 5 evidence chunks
   ↓
LLM
```

The retriever can also filter by selected company.

## 7. Citations

Before the LLM call, retrieved chunks are assigned source IDs:

```text
S1 -> MSFT | Annual Report | page 42
S2 -> MSFT | Earnings Call | page 7
```

The model is instructed to cite claims with `[S1]`, `[S2]`. The UI then shows the actual document/page citation and expandable source text.

If evidence is missing, the expected answer is:

> I could not find sufficient evidence in the uploaded documents.

## 8. Financial metrics

Metric extraction is deliberately conservative. The system uses retrieved evidence plus simple pattern matching to surface **candidates**, not guaranteed facts.

Every candidate includes:

- company
- metric
- year
- value
- unit
- source
- page
- confidence label

If extraction is ambiguous, verify it against the document instead of treating it as ground truth.

## 9. Company comparison

Select multiple companies and run the comparison tab. The system asks the LLM to compare:

- revenue growth
- profitability
- operating margin
- free cash flow
- debt
- cash
- R&D
- business segments
- risks
- management outlook

Only retrieved uploaded-document evidence is used.

## 10. Investment thesis

The thesis workflow retrieves evidence around growth, profitability, competitive advantages, capital allocation, management outlook, risks, and valuation commentary if available.

It produces:

- Investment Thesis
- Bull Case
- Bear Case
- Key Catalysts
- Key Risks
- What to Monitor

It does **not** make a BUY/SELL recommendation.

## 11. Risk analysis

The risk workflow looks for supported evidence around:

- market
- credit
- liquidity
- regulatory
- competitive
- operational
- technology
- geographic

The output should contain evidence and source citations, rather than invented risk statements.

## 12. Evaluation

Run:

```powershell
python scripts/evaluate_rag.py
```

The included lightweight evaluation checks retrieval Hit@5, Hit@10, and average similarity over 15 manually written questions. It is intentionally small and easy to inspect.

For a stronger portfolio write-up, compare:

- dense retrieval
- dense retrieval + reranking

and record retrieval accuracy, answer quality, and latency on your own uploaded documents.

## 13. Tests

Run:

```powershell
pytest -q
```

Tests cover:

- chunk creation
- metadata preservation
- FAISS retrieval
- empty retrieval
- citation generation
- context construction

## 14. Demo flow

### Demo 1 — Single-company research

Upload a Microsoft annual report.

Ask:

```text
What are Microsoft's primary growth drivers?
```

Show the answer and source pages.

### Demo 2 — Company comparison

Upload Microsoft and Amazon reports.

Ask:

```text
Compare their cloud businesses.
```

Show the comparison and citations.

### Demo 3 — Thesis

Ask:

```text
Generate an investment thesis for Microsoft.
```

Show:

- bull case
- bear case
- catalysts
- risks
- monitoring metrics
- citations

### Demo 4 — Metric

Ask:

```text
What was Microsoft's revenue in 2024?
```

Show the metric candidate and its source page.

## 15. Getting public documents

For a portfolio demo, use documents you are legally allowed to access and analyze, such as public-company filings available from official regulatory filing portals or company investor-relations pages. Do not place copyrighted reports in the Git repository.

## 16. Folder structure

```text
ai_financial_research_analyst/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── config/
│   └── config.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── vector_store/
├── src/
│   ├── chunker.py
│   ├── citations.py
│   ├── company_comparison.py
│   ├── embeddings.py
│   ├── financial_metrics.py
│   ├── llm.py
│   ├── pdf_loader.py
│   ├── rag_pipeline.py
│   ├── reranker.py
│   ├── retriever.py
│   ├── risk_analysis.py
│   ├── router.py
│   └── vector_store.py
├── scripts/
│   ├── evaluate_rag.py
│   ├── ingest_documents.py
│   └── rebuild_index.py
├── tests/
│   ├── test_chunking.py
│   ├── test_rag.py
│   └── test_retrieval.py
└── docs/
    └── architecture.md
```

## 17. Limitations

- Scanned PDFs without an OCR text layer are not supported by the base parser.
- Table extraction is imperfect.
- Regex metric extraction is only a candidate-finding helper.
- LLM output quality depends on the selected provider/model.
- RAG can still fail when the relevant evidence was not retrieved.
- Financial information should be independently verified.
- This is a portfolio-scale local system, not a production trading/research platform.

## 18. Future improvements

- OCR for scanned filings
- Better table extraction
- Hybrid BM25 + dense retrieval
- Query expansion
- Better financial-table parsing
- Automatic citation verification
- More systematic RAG evaluation
- Local model benchmarking
- Optional cloud deployment
- Time-aware financial data normalization


## 19. Evaluation methodology

The repository includes `eval/questions.json`, a small manually curated evaluation set for the included Microsoft FY2025 report. Each question has:

- company
- expected evidence page(s)
- supporting keywords

Run:

```powershell
python scripts/evaluate_rag.py
```

The evaluator reports:

- **Recall@5:** fraction of questions where at least one expected evidence page appears in the top 5 retrieved results.
- **Recall@10:** same metric for the top 10.
- **MRR:** mean reciprocal rank of the first expected evidence page.
- **Average similarity:** diagnostic similarity score, not an accuracy metric.

This is intentionally a retrieval evaluation. It does not claim that an LLM answer is factually correct. For answer evaluation, manually review citation correctness and faithfulness, or add a separate judge/evidence-verification benchmark.

## 20. Citation quality

Retrieved chunks from the same company/document/page are consolidated into one visible source before source IDs are assigned. This prevents a single annual-report page from appearing repeatedly as separate citations.

The UI also reports:

- evidence sources retrieved
- citations used
- citation coverage
- invalid citation IDs

An invalid source ID is treated as unverified rather than silently mapped to another source.

## 21. Interview-ready engineering story

A concise way to explain the system:

> I built a local financial RAG system where annual-report pages are extracted with metadata, chunked, embedded with BGE, indexed in FAISS, retrieved with company filtering, optionally reranked with a cross-encoder, and passed to an OpenAI-compatible LLM. I added page-grounded citations and a retrieval benchmark using Recall@5, Recall@10 and MRR so the system can be evaluated instead of relying only on subjective demos.

Key trade-offs:

- **FAISS over a managed vector DB:** local, reproducible and sufficient for portfolio-scale data.
- **Dense retrieval + optional reranking:** fast candidate generation followed by more precise scoring.
- **Page-level metadata:** enables auditable financial answers.
- **Rule-based router:** transparent and easy to debug instead of hiding behavior inside a complex agent framework.
- **Candidate-based metric extraction:** avoids presenting regex output as verified accounting data.
