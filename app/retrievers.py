"""The two halves of hybrid search.

- DenseRetriever: meaning-based search. Embeds the query with OpenAI and
  asks Supabase (pgvector) for the closest chunks.
- KeywordRetriever: keyword search with BM25, run inside Postgres
  (sql/002_keyword_search.sql). Nothing is loaded into the API's memory, and
  newly ingested chunks are searchable right away.

Both return Hit objects keyed by the same chunk ID (e.g. "PMC1234567::c12"),
so fusion can tell when they found the same chunk.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeVar

import httpx

log = logging.getLogger("rag")
T = TypeVar("T")

# Network hiccups worth one more try (dropped/reset connections, timeouts).
TRANSIENT_ERRORS = (httpx.TransportError,)


def with_retry(fn: Callable[[], T], attempts: int = 2, delay: float = 0.5) -> T:
    """Run fn, retrying transient network errors with a short, growing delay."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except TRANSIENT_ERRORS as exc:
            if attempt == attempts:
                raise
            log.warning("Transient error (%s), retrying in %.1fs", type(exc).__name__, delay * attempt)
            time.sleep(delay * attempt)
    raise AssertionError("unreachable")


@dataclass
class Hit:
    id: str
    paper_id: str
    title: str
    content: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0


class Retriever(Protocol):
    """Anything with a search(query) method can be used in the pipeline.

    That's how BM25 can later move to Elasticsearch/OpenSearch without
    touching the rest of the code.
    """

    name: str

    def search(self, query: str) -> list[Hit]: ...


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


# --------------------------------------------------------------------------
# Dense retrieval (Supabase pgvector)
# --------------------------------------------------------------------------
class DenseRetriever:
    name = "dense"

    def __init__(self, client, embedder: Embedder, match_function: str, k: int):
        self.client = client
        self.embedder = embedder
        self.match_function = match_function  # e.g. match_chunks_1536
        self.k = k
        self._vectors: dict[str, list[float]] = {}

    def prepare(self, queries: list[str]) -> None:
        """Embed all queries in ONE OpenAI call before the parallel searches."""
        vectors = with_retry(lambda: self.embedder.embed_documents(queries))
        self._vectors = dict(zip(queries, vectors))

    def search(self, query: str) -> list[Hit]:
        vector = self._vectors.get(query)
        if vector is None:  # not prepared (e.g. called directly)
            vector = with_retry(lambda: self.embedder.embed_query(query))
        rows = with_retry(
            lambda: self.client.rpc(
                self.match_function, {"query_embedding": vector, "match_count": self.k}
            ).execute().data
        ) or []
        return [
            Hit(r["id"], r["paper_id"], r.get("title") or "", r["content"], r.get("metadata") or {}, r["similarity"])
            for r in rows
        ]


# --------------------------------------------------------------------------
# Keyword retrieval (BM25 inside Postgres)
# --------------------------------------------------------------------------
KEYWORD_FUNCTION = "keyword_search_chunks"
MIGRATION_HINT = "Run sql/002_keyword_search.sql in the Supabase SQL editor."


class KeywordRetriever:
    name = "bm25"

    def __init__(self, client, k: int):
        self.client = client
        self.k = k

    def search(self, query: str) -> list[Hit]:
        rows = with_retry(
            lambda: self.client.rpc(KEYWORD_FUNCTION, {"query_text": query, "match_count": self.k}).execute().data
        ) or []
        return [
            Hit(r["id"], r["paper_id"], r.get("title") or "", r["content"], r.get("metadata") or {}, r["score"])
            for r in rows
        ]

    def count(self) -> int:
        """Number of chunks in the library (live)."""
        res = with_retry(lambda: self.client.table("chunks").select("id", count="exact").limit(1).execute())
        return res.count or 0

    def check(self) -> int:
        """Fail fast at startup with a clear message if setup is missing."""
        n = self.count()
        if n == 0:
            raise RuntimeError("No chunks in Supabase. Run ingestion first (python -m ingest all).")
        try:
            self.search("diet")
        except Exception as exc:  # function missing, or stats not built yet
            raise RuntimeError(f"Keyword search isn't set up in Supabase ({exc}). {MIGRATION_HINT}") from exc
        return n
