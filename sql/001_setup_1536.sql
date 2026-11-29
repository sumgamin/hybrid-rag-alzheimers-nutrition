-- Supabase setup for phase 1 (full-size 1536-dim embeddings).
-- Run once in Supabase: SQL Editor -> New query -> Run.

-- 1. Vector support
create extension if not exists vector with schema extensions;

-- 2. Text + metadata: stored once, shared by every embedding size
create table public.chunks (
  id        text primary key,     -- shared chunk ID (also used by BM25), e.g. "PMC1234567::c12"
  paper_id  text not null,        -- PMC ID
  title     text,
  content   text not null,        -- plain chunk text (~400 tokens)
  metadata  jsonb not null default '{}'::jsonb   -- section, year, journal, chunking settings...
);
alter table public.chunks enable row level security;

-- 3. Embeddings at full size (1536). Smaller sizes get their own tables in phase 2.
create table public.chunk_embeddings_1536 (
  chunk_id  text primary key references public.chunks(id) on delete cascade,
  embedding extensions.vector(1536) not null
);
create index on public.chunk_embeddings_1536
  using hnsw (embedding extensions.vector_cosine_ops);
alter table public.chunk_embeddings_1536 enable row level security;

-- 4. Search function: returns the chunks closest to a query embedding
create or replace function public.match_chunks_1536(
  query_embedding extensions.vector(1536),
  match_count int default 5
)
returns table (id text, paper_id text, title text, content text, metadata jsonb, similarity float)
language sql stable
set search_path = public, extensions
as $$
  select c.id, c.paper_id, c.title, c.content, c.metadata,
         1 - (e.embedding <=> query_embedding) as similarity
  from public.chunk_embeddings_1536 e
  join public.chunks c on c.id = e.chunk_id
  order by e.embedding <=> query_embedding
  limit match_count;
$$;
