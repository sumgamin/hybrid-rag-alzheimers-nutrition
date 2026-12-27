"""The two halves of hybrid search.

- DenseRetriever: meaning-based search. Embeds the query with OpenAI and
  asks Supabase (pgvector) for the closest chunks.
- BM25Retriever: keyword search. Loads all chunk texts from Supabase once at
  startup and scores them in memory with BM25.

Both return Hit objects keyed by the same chunk ID (e.g. "PMC1234567::c12"),
so fusion can tell when they found the same chunk.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeVar

import httpx
from rank_bm25 import BM25Okapi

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
# Keyword retrieval (BM25, in memory)
# --------------------------------------------------------------------------
STOPWORDS = set(
    """a an and are as at be been but by can could did do does for from had has have how
    i if in into is it its may might more most of on or other our over should so such than
    that the their them then there these they this those through to was were what when where
    which while who why will with within would you your about after also among between both
    each during however per vs""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without common stopwords."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Retriever:
    name = "bm25"

    def __init__(self, hits: list[Hit], k: int):
        if not hits:
            raise ValueError("BM25 index is empty: no chunks found. Run ingestion first.")
        self.hits = hits
        self.k = k
        # Index the title too, so paper-level terms help each chunk.
        self.index = BM25Okapi([tokenize(f"{h.title} {h.content}") for h in hits])

    def search(self, query: str) -> list[Hit]:
        terms = tokenize(query)
        if not terms:
            return []
        scores = self.index.get_scores(terms)
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.k]
        return [
            Hit(**{**self.hits[i].__dict__, "score": float(scores[i])})
            for i in best
            if scores[i] > 0
        ]


def load_all_chunks(client, page_size: int = 1000) -> list[Hit]:
    """Read every chunk from Supabase (paged), for the BM25 index."""
    hits: list[Hit] = []
    start = 0
    while True:
        rows = (
            client.table("chunks")
            .select("id, paper_id, title, content, metadata")
            .order("id")
            .range(start, start + page_size - 1)
            .execute()
            .data
        )
        hits.extend(Hit(r["id"], r["paper_id"], r.get("title") or "", r["content"], r.get("metadata") or {}) for r in rows)
        if len(rows) < page_size:
            return hits
        start += page_size
