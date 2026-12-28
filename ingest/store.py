"""Embed chunks with OpenAI and save them to Supabase.

Text goes to `chunks`; vectors go to `chunk_embeddings_<EMBED_DIM>`. Running
the embed step again with a different EMBED_DIM fills a new embeddings table
without touching the text (phase 2: dimensionality reduction).
"""
from __future__ import annotations

from typing import Iterable, Protocol

from .chunking import Chunk

UPSERT_BATCH = 100      # rows per Supabase request
EMBED_BATCH = 200       # texts per OpenAI request (~85K tokens, under the limit)


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def make_embedder(api_key: str, model: str, dim: int) -> Embedder:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=model, dimensions=dim, api_key=api_key, chunk_size=EMBED_BATCH)


def make_supabase(url: str, key: str):
    from supabase import create_client

    return create_client(url, key)


def _batches(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def upload_chunks(client, chunks: list[Chunk]) -> int:
    """Insert or update chunk text + metadata. Safe to re-run."""
    for batch in _batches([c.to_row() for c in chunks], UPSERT_BATCH):
        client.table("chunks").upsert(batch).execute()
    refresh_keyword_stats(client)
    return len(chunks)


def clear_supabase(client) -> None:
    """Delete every chunk. Embedding rows go too (ON DELETE CASCADE)."""
    # Supabase requires a filter on delete; this one matches every row.
    client.table("chunks").delete().neq("id", "").execute()
    refresh_keyword_stats(client)


def refresh_keyword_stats(client) -> None:
    """Rebuild BM25 word statistics after chunks change (sql/002_keyword_search.sql).

    New chunks are searchable immediately; this keeps the word weights accurate.
    """
    client.rpc("refresh_keyword_stats").execute()


def existing_embedding_ids(client, table: str) -> set[str]:
    """Chunk IDs that already have a vector in this table (to skip re-embedding)."""
    ids: set[str] = set()
    start, page = 0, 1000
    while True:
        rows = client.table(table).select("chunk_id").range(start, start + page - 1).execute().data
        ids.update(r["chunk_id"] for r in rows)
        if len(rows) < page:
            return ids
        start += page


def embed_and_upload(client, embedder: Embedder, chunks: list[Chunk], table: str, dim: int) -> int:
    """Embed chunks that don't have a vector yet and store them. Returns count embedded."""
    done = existing_embedding_ids(client, table)
    todo = [c for c in chunks if c.id not in done]
    for batch in _batches(todo, EMBED_BATCH):
        vectors = embedder.embed_documents([c.embedding_text() for c in batch])
        for v in vectors:
            if len(v) != dim:
                raise ValueError(f"Expected {dim}-dim vectors, got {len(v)}. Check EMBED_DIM.")
        rows = [{"chunk_id": c.id, "embedding": v} for c, v in zip(batch, vectors)]
        for part in _batches(rows, UPSERT_BATCH):
            client.table(table).upsert(part).execute()
    return len(todo)
