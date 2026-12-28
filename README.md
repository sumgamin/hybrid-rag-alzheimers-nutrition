# Hybrid RAG: Alzheimer's Disease & Nutrition

> 🚧 **Work in progress.** Phase 1 (ingestion, hybrid retrieval, API) works locally; Docker and AWS deployment are next.

A retrieval-augmented generation (RAG) API that answers questions about **nutrition and Alzheimer's disease / dementia** using open-access research papers from **PubMed Central**. Every answer is grounded in retrieved paper excerpts and cites its sources.

> ⚠️ For research and educational purposes only. Not medical advice.

## How it works

```mermaid
flowchart LR
    Q[User question] --> D[LLM: split into sub-queries]
    D --> P{{For each sub-query, in parallel}}
    P --> V[Dense search<br/>Supabase pgvector]
    P --> B[BM25 keyword search<br/>Supabase Postgres]
    V --> F1[RRF: fuse per sub-query]
    B --> F1
    F1 --> F2[RRF: fuse across sub-queries]
    F2 --> R[LLM rerank: score ~20 candidates 0-10]
    R --> C[Max 2 chunks per paper, top 7]
    C --> A[LLM: answer with citations]
```

1. **Query decomposition:** an LLM rewrites the question into several focused sub-queries (the original question is searched too).
2. **Hybrid retrieval:** each sub-query runs **dense** (meaning) search in Supabase pgvector and **BM25** (keyword) search in Postgres, in parallel.
3. **Two-stage Reciprocal Rank Fusion:** results are merged per sub-query, then across sub-queries, using one shared chunk ID.
4. **Reranking:** an LLM scores the ~20 best fused chunks for how well each answers the question; the best 7 are kept, at most 2 per paper.
5. **Grounded answer:** the LLM answers only from the retrieved chunks and cites each paper.

## Tech stack

| Layer | Choice |
|---|---|
| Data | PubMed Central open-access papers (NCBI E-utilities) |
| Chunking | LangChain recursive splitter, 400 tokens / 60 overlap (tiktoken), split within paper sections |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims; configurable) |
| Vector store | Supabase Postgres + pgvector (HNSW index) |
| Keyword search | BM25 in Postgres (full-text index + SQL function) |
| LLM | OpenAI chat model (configurable) |
| Orchestration | LangChain (LCEL) |
| API | FastAPI (`/v1/ask`, `/v1/retrieve`, `/health`) |
| Packaging / deploy | Docker (`python:3.13-slim`, pinned `requirements.lock`), AWS *(planned)* |

## Project structure

```
app/              # FastAPI app + retrieval pipeline
  config.py       # all settings, read from .env
  retrievers.py   # dense (pgvector) + BM25 keyword (Postgres) retrievers
  fusion.py       # Reciprocal Rank Fusion
  pipeline.py     # decompose -> parallel hybrid retrieval -> 2-stage RRF -> rerank -> cited answer
  rerank.py       # LLM reranker (structured 0-10 scores)
  prompts.py      # LLM prompts
  factory.py      # wires OpenAI + Supabase into the pipeline
  main.py         # FastAPI app
ingest/           # PMC papers -> chunks -> embeddings -> Supabase
  pmc.py          # NCBI E-utilities search + full-text download
  jats.py         # parse PMC XML into clean sections (drops tables, refs, funding...)
  chunking.py     # 400-token chunks within sections, shared chunk IDs
  store.py        # OpenAI embeddings + Supabase upserts
scripts/          # test_questions.py: ask the running API a set of test questions
sql/              # Supabase setup scripts
tests/            # unit tests (no API keys needed)
Dockerfile        # API image (app/ only; keys passed in at run time)
docker-compose.yml
requirements.txt  # API packages (ranges);  requirements.lock: exact versions for Docker
```

## Setup

Requires **Python 3.10+**.

1. **Supabase:** create a free project, then run [`sql/001_setup_1536.sql`](sql/001_setup_1536.sql) and [`sql/002_keyword_search.sql`](sql/002_keyword_search.sql) in the SQL Editor (in that order).
2. **Environment:** copy `.env.example` to `.env` and fill in your OpenAI key, Supabase URL and secret key, and contact email for NCBI.
3. **Install and test:**
   ```bash
   python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements-ingest.txt   # API + ingestion + test packages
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
5. **Run the API:**
   ```bash
   uvicorn app.main:app --reload
   ```
   Startup checks that Supabase has chunks and that keyword search is set up. Open **http://localhost:8000/docs** to try it in the browser, or:
   ```bash
   curl -s localhost:8000/v1/ask -H 'Content-Type: application/json' \
     -d '{"question": "Does the Mediterranean diet slow cognitive decline?"}'
   ```
   Add `"rerank": false` to the body to skip reranking for one request. The response contains the `answer` with `[n]` citations, the `sources` (PMC ID, title, section, link, rerank score, and whether dense search, BM25 or both found it), the `sub_queries` used, and timings. `/v1/retrieve` returns the fused chunks without calling the answer LLM.

   Logs go to the terminal and to `logs/app.log` (git-ignored, rotates at 2 MB). Each `/v1/ask` writes one summary line (sub-queries, sources, failed searches, timings), and any error writes its full traceback there.

   To check answers on a set of 12 test questions: `python scripts/test_questions.py` (add `--no-rerank` to compare).

### Run with Docker

```bash
docker compose up --build        # builds the image and starts the API on http://localhost:8000
```
- The image holds only the API code (`app/`) and the packages in `requirements.lock` (exact versions tested locally). Ingestion, tests, data and `.env` stay out (see `.dockerignore`).
- Keys are read from `.env` when the container starts (`env_file`), never copied into the image. On AWS they come from Parameter Store instead.
- Logs: `docker compose logs -f`, and `./logs/app.log` (mounted into the container).
- Runs as a non-root user, with a health check on `/health`. If Supabase can't be reached at start-up, the container exits with a clear error instead of serving broken answers.
- Without compose: `docker build -t hybrid-rag-api .` then `docker run --rm -p 8000:8000 --env-file .env hybrid-rag-api`.

### Ingestion details

- **Search:** open-access papers from 2018 or later with **both topics in the title**: Alzheimer's, dementia or cognitive decline/impairment/function, and a diet term (diet, nutrition, nutrients, food, vitamins, supplements, intake, Mediterranean, omega-3, polyphenols, fasting, ketogenic…). PMC lists the newest papers first, so papers are picked **evenly across the whole result list** to cover the full date range. Records without full text are skipped, and a summary of years and sample titles is printed for a quick check.
- **Cleaning:** tables, figures, formulas, references and non-scientific sections (funding, conflicts of interest, author contributions…) are removed; sub-section headings are kept.
- **Chunking:** each section is split on its own (paragraphs → sentences → words) into ≤400-token chunks with 60 tokens of overlap, counted with `tiktoken`. Chunk IDs look like `PMC1234567::c12` and are shared by vector search and BM25.
- **Embeddings:** each chunk is embedded with a short header (paper title + section) for context; BM25 and the LLM use the plain text.
- Downloaded papers stay in `data/` (git-ignored) and are not published in this repo.

## Design decisions

- **One shared chunk ID** (`PMC1234567::c12`) across pgvector and BM25, so RRF can recognise when both retrievers found the same chunk.
- **RRF instead of score blending:** BM25 scores and cosine similarities are on different scales; RRF uses only ranks.
- **LLM reranking (on by default):** RRF only merges rankings, so it can't tell a results paragraph from a methods section. The ~20 best fused chunks go to the LLM in one call, which scores each 0–10 for how well it answers the question; chunks below 2 are dropped. Each request can send `"rerank": false` to compare with plain RRF, and if the reranker fails the response falls back to RRF order with a warning. Cost is about $0.001 per question.
- **At most 2 chunks per paper** in the final 7, so one long review can't fill every citation slot.
- **Two-stage fusion:** dense + BM25 per sub-query (top 3), then across sub-queries (top 7), so no single sub-query dominates.
- **Parallel retrieval:** LangChain `RunnableParallel` runs both retrievers at once, and `.batch()` runs all sub-queries at once (5 queries × 2 retrievers = 10 searches concurrently).
- **Original question always searched**, plus LLM sub-queries from **structured output** (no fragile JSON parsing; falls back to the question alone if the LLM step fails).
- **Resilient retrieval:** all sub-queries are embedded in **one** OpenAI call; network errors get one retry with a short backoff; if a single search still fails, the answer is built from the other searches and the response carries a `warnings` field (the request only fails if every search fails). Supabase uses an **HTTP/1.1 connection pool**, since parallel threads sharing supabase-py's default HTTP/2 connection caused intermittent `ReadError`s.
- **BM25 inside Postgres** ([`sql/002_keyword_search.sql`](sql/002_keyword_search.sql)): a full-text index plus a SQL function with the standard BM25 formula, so the API keeps nothing in memory and new papers are searchable as soon as they're saved. Word statistics (how many chunks contain each word) are stored in a small table that ingestion refreshes. To stay fast at scale, informative words pick ~100 candidates with Postgres's built-in ranking, then those get the exact BM25 score. Checked against a Python BM25 on 100 random queries (identical top 5 and scores); on 50,000 synthetic chunks a typical search takes ~100 ms.
- **Grounded answers:** the LLM may only use the numbered excerpts, must cite them, says so when the papers don't cover a question, and every response carries a "not medical advice" notice.

## Roadmap

- [x] Supabase schema (text and embeddings stored separately)
- [x] PMC ingestion: download → clean sections → chunk → embed → Supabase
- [x] Hybrid retrieval pipeline + FastAPI
- [x] Resilient retrieval (retries, graceful degradation) and file logging
- [x] LLM reranking + per-paper limit
- [x] Keyword search moved into Postgres (ready for a larger library)
- [x] Docker
- [ ] Deploy to AWS
- [ ] Larger library (1,000+ papers) with automatic updates every few days
- [ ] Phase 2: embedding dimensionality reduction (1536 → 512 / 256), with an evaluation of retrieval quality vs. storage and latency
