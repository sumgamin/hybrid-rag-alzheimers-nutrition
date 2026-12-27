# Hybrid RAG: Alzheimer's Disease & Nutrition

> 🚧 **Work in progress.** Building phase 1. Sections marked *(planned)* are not implemented yet.

A retrieval-augmented generation (RAG) API that answers questions about **nutrition and Alzheimer's disease / dementia** using open-access research papers from **PubMed Central**. Every answer is grounded in retrieved paper excerpts and cites its sources.

> ⚠️ For research and educational purposes only. Not medical advice.

## How it works

```mermaid
flowchart LR
    Q[User question] --> D[LLM: split into sub-queries]
    D --> P{{For each sub-query, in parallel}}
    P --> V[Dense search<br/>Supabase pgvector]
    P --> B[BM25 keyword search<br/>in-app]
    V --> F1[RRF: fuse per sub-query]
    B --> F1
    F1 --> F2[RRF: fuse across sub-queries]
    F2 --> A[LLM: answer with citations]
```

1. **Query decomposition:** an LLM rewrites the question into several focused sub-queries (the original question is searched too).
2. **Hybrid retrieval:** each sub-query runs **dense** (meaning) search in Supabase pgvector and **BM25** (keyword) search, in parallel.
3. **Two-stage Reciprocal Rank Fusion:** results are merged per sub-query, then across sub-queries, using one shared chunk ID.
4. **Grounded answer:** the LLM answers only from the retrieved chunks and cites each paper.

## Tech stack

| Layer | Choice |
|---|---|
| Data | PubMed Central open-access papers (NCBI E-utilities) |
| Chunking | LangChain recursive splitter, 400 tokens / 60 overlap (tiktoken), split within paper sections |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims; configurable) |
| Vector store | Supabase Postgres + pgvector (HNSW index) |
| Keyword search | BM25 (`rank_bm25`), in memory |
| LLM | OpenAI chat model (configurable) |
| Orchestration | LangChain (LCEL) |
| API | FastAPI *(planned)* |
| Packaging / deploy | Docker *(planned)*, AWS *(planned)* |

## Project structure

```
app/              # FastAPI app + retrieval pipeline
  config.py       # all settings, read from .env
ingest/           # PMC papers -> chunks -> embeddings -> Supabase
  pmc.py          # NCBI E-utilities search + full-text download
  jats.py         # parse PMC XML into clean sections (drops tables, refs, funding...)
  chunking.py     # 400-token chunks within sections, shared chunk IDs
  store.py        # OpenAI embeddings + Supabase upserts
sql/              # Supabase setup scripts
tests/            # unit tests (no API keys needed)
```

## Setup

Requires **Python 3.10+**.

1. **Supabase:** create a free project, then run [`sql/001_setup_1536.sql`](sql/001_setup_1536.sql) in the SQL Editor.
2. **Environment:** copy `.env.example` to `.env` and fill in your OpenAI key, Supabase URL and secret key, and contact email for NCBI.
3. **Install and test:**
   ```bash
   python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements-ingest.txt
   pytest
   ```
4. **Ingest papers** (each step is safe to re-run):
   ```bash
   python -m ingest download   # ~100 open-access PMC papers -> data/
   python -m ingest chunk      # 400-token chunks -> data/chunks.jsonl
   python -m ingest upload     # chunk text -> Supabase `chunks`
   python -m ingest embed      # vectors -> Supabase `chunk_embeddings_1536`
   ```
   Or run everything with `python -m ingest all`. To start over (new query, new chunk size), run `python -m ingest reset` first: it deletes `data/` and all rows in Supabase.
5. **Run the API** *(planned)*

### Ingestion details

- **Search:** open-access papers from 2018 or later with **both topics in the title**: Alzheimer's, dementia or cognitive decline/impairment/function, and a diet term (diet, nutrition, nutrients, food, vitamins, supplements, intake, Mediterranean, omega-3, polyphenols, fasting, ketogenic…). PMC lists the newest papers first, so papers are picked **evenly across the whole result list** to cover the full date range. Records without full text are skipped, and a summary of years and sample titles is printed for a quick check.
- **Cleaning:** tables, figures, formulas, references and non-scientific sections (funding, conflicts of interest, author contributions…) are removed; sub-section headings are kept.
- **Chunking:** each section is split on its own (paragraphs → sentences → words) into ≤400-token chunks with 60 tokens of overlap, counted with `tiktoken`. Chunk IDs look like `PMC1234567::c12` and are shared by vector search and BM25.
- **Embeddings:** each chunk is embedded with a short header (paper title + section) for context; BM25 and the LLM use the plain text.
- Downloaded papers stay in `data/` (git-ignored) and are not published in this repo.

## Roadmap

- [x] Supabase schema (text and embeddings stored separately)
- [x] PMC ingestion: download → clean sections → chunk → embed → Supabase
- [ ] Phase 1: hybrid retrieval → FastAPI → Docker
- [ ] Deploy to AWS
- [ ] Phase 2: embedding dimensionality reduction (1536 → 512 / 256), with an evaluation of retrieval quality vs. storage and latency
