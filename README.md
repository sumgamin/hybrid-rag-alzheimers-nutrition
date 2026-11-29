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
app/            # FastAPI app + retrieval pipeline
  config.py     # all settings, read from .env
ingest/         # download, chunk, embed and store papers (planned)
sql/            # Supabase setup scripts
tests/          # unit tests with fake models (planned)
```

## Setup

1. **Supabase:** create a free project, then run [`sql/001_setup_1536.sql`](sql/001_setup_1536.sql) in the SQL Editor.
2. **Environment:** copy `.env.example` to `.env` and fill in your OpenAI key, Supabase URL and secret key, and contact email for NCBI.
3. **Ingest papers** *(planned)*
4. **Run the API** *(planned)*

## Roadmap

- [x] Supabase schema (text and embeddings stored separately)
- [ ] Phase 1: PMC ingestion → hybrid retrieval → FastAPI → Docker
- [ ] Deploy to AWS
- [ ] Phase 2: embedding dimensionality reduction (1536 → 512 / 256), with an evaluation of retrieval quality vs. storage and latency
