# PDF-Query (V2)
A production-grade RAG pipeline built with **LangChain**, **DataStax Astra DB (Cassandra)**, and **Google Gemini AI**. Refactored from V1 to add page-aware ingestion, hybrid retrieval with local reranking, structured citations with hallucination guardrails, conversational memory, Langfuse observability, and automated RAGAS evaluation.

## Dataflow Diagram

```mermaid
graph TD
    subgraph Ingestion_Flow
        A[PDF Document] --> B["PyMuPDF (fitz) Page-by-Page Extraction"]
        B --> C["RecursiveCharacterTextSplitter<br/>(source, page, session_id metadata)"]
        C --> D["Google Gemini Embeddings<br/>(gemini-embedding-001, batch_size=50 + 429 retry)"]
        D --> E["Vector Database (Astra DB / Cassandra)<br/>Multi-tenant session_id isolation"]
    end

    subgraph Query_Flow
        F[User Question + Last 4 Turns] --> G["Query Rewriter<br/>(Gemini LLM)"]
        G --> H1["Astra DB Vector Search<br/>(session_id filter, top 10)"]
        G --> H2["BM25 Keyword Search<br/>(in-memory, top 10)"]
        E --> H1
        H1 --> I["Hybrid RRF Fusion<br/>(deduplicated)"]
        H2 --> I
        I --> J["FlashRank Local CPU Reranker<br/>(top 3 chunks)"]
        J --> K["Structured Generation<br/>(gemini-3.5-flash-lite + Pydantic RAGResponse)"]
        K --> L["Answer + Confidence Score<br/>+ Expandable Page Citations"]
        G -. "Langfuse CallbackHandler" .-> M["Langfuse Observability<br/>(latency & tokens)"]
        K -. "Langfuse CallbackHandler" .-> M
    end
```

## Setup

1. **Install Dependencies** (Python 3.11 or 3.12 recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables**:
   Create a `.env` file based on `.env.example` and add your credentials:
   - `ASTRA_DB_APPLICATION_TOKEN` *(required)*
   - `ASTRA_DB_ID` *(required)*
   - `GOOGLE_API_KEY` *(required)*
   - `LANGFUSE_PUBLIC_KEY` *(optional, for tracing)*
   - `LANGFUSE_SECRET_KEY` *(optional, for tracing)*
   - `LANGFUSE_HOST` *(optional, default: `https://cloud.langfuse.com`)*
   - `MAX_FREE_TIER_PAGES` *(optional, default: `20`; set to `0` for unlimited)*
   - `EVAL_PDF_PATH` *(optional, for `tests/eval_rag_20.py`)*

## How to Run

Launch the Streamlit application:
```bash
streamlit run app.py
```

Run unit tests (offline):
```bash
pytest tests/test_core.py
```

Run RAGAS evaluation:
```bash
# 20-page benchmark (default)
python tests/eval_rag_20.py --pdf "path/to/file.pdf"

# Re-run without re-indexing
python tests/eval_rag_20.py --pdf "path/to/file.pdf" --skip-index

# 120-page benchmark
python tests/eval_rag_120.py --pdf "path/to/file.pdf" --max-pages 120
```

## Features
- **Page-Aware Ingestion**: Extracts text page-by-page with **PyMuPDF (`fitz`)** and splits on paragraph/sentence boundaries via `RecursiveCharacterTextSplitter`, attaching `source`, `page`, and `session_id` metadata to every chunk.
- **No 50-Chunk Cap + Rate-Limit Resilience**: Batch-inserts all chunks (`batch_size=50`) with automatic `429 RESOURCE_EXHAUSTED` retry-with-backoff and a configurable free-tier page cap (`MAX_FREE_TIER_PAGES=20`) with toast + sidebar warning banner.
- **Multi-Tenant Isolation**: Filters Astra DB vector queries by `session_id` (UUID per upload in the UI; deterministic SHA-256 `doc_hash` in evals) so uploaded PDFs never bleed into each other.
- **Hybrid Retrieval + Local Reranking**: Combines Astra DB dense vector search and in-memory BM25 keyword search using a custom **Reciprocal Rank Fusion (RRF)** `HybridRetriever` (zero `langchain-classic` dependency), deduplicates across metadata types, and reranks the top 10 chunks down to the top 3 locally on CPU with **FlashRank**.
- **Structured Citations & Hallucination Guardrails**: Enforces a Pydantic `RAGResponse` schema (`answer`, `confidence_score`, deduplicated `page_citations`) on `gemini-3.5-flash-lite`, returning `"Not found in the provided document"` when context is missing.
- **Conversational Memory**: Rewrites follow-up questions using the last 4 turns of chat history before retrieval.
- **Observability & Evaluation**: Traces both query rewriting and generation with **Langfuse**, includes offline `pytest` tests, **RAGAS** evaluation scripts, and automated checks via **GitHub Actions** (`.github/workflows/eval.yml`).

## V1 vs V2 Benchmark Results

Evaluated apples-to-apples against *Cracking the Coding Interview (6th Edition)* using `gemini-3.5-flash-lite` + `gemini-embedding-001` via RAGAS (`AnswerRelevancy(strictness=1)`):

| Metric | V1 (18 Qs, `texts[:50]`) | V2 (20p, before dedup) | V2 (20p, after dedup) | **V1 → V2 Gain (20p)** | V2 (119p, before dedup) | V2 (119p, after dedup) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Faithfulness** | 0.6991 | 0.7778 | **0.8333** | **+0.1342 (+19.2%)** | 0.8796 | **0.9474** |
| **Answer Relevancy** | 0.4228 | 0.5738 | **0.6193** | **+0.1965 (+46.5%)** | N/A *(pre-`strictness=1`)* | **0.7345** |
| **Context Precision** | 0.3009 | 0.6481 | **0.6481** | **+0.3472 (+115.4%, 2.15×)** | 0.6667 | **0.6623** |

## Project Structure
```text
├── app.py                     # Streamlit UI (session state, upload, chat, citations)
├── src/
│   ├── config.py              # Env loading, CassIO init, Gemini LLM & embeddings
│   ├── ingestion.py           # PyMuPDF extraction, recursive splitting, Astra DB batch insert
│   ├── retriever.py           # Custom RRF HybridRetriever (Vector + BM25) & FlashRank reranker
│   ├── chain.py               # Query rewriter, RAGResponse Pydantic schema, generation chain
│   └── pipeline.py            # End-to-end RAG orchestrator with parse retry
├── tests/
│   ├── test_core.py           # Offline pytest unit tests
│   ├── eval_rag_20.py         # 20-page (18 Qs) RAGAS benchmark suite
│   └── eval_rag_120.py        # 120-page (19 Qs) RAGAS benchmark suite
├── .github/workflows/eval.yml # CI workflow for pytest & RAGAS eval
├── .env.example               # Environment variable template
└── requirements.txt
```

# Resources
- [DataStax Astra DB](https://astra.datastax.com/)
- [Google AI Studio](https://aistudio.google.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [FlashRank](https://github.com/PrithivirajDamodaran/FlashRank)
- [RAGAS Documentation](https://docs.ragas.io/)
- [Langfuse Documentation](https://langfuse.com/docs)
