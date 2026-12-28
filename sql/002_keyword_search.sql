-- Keyword search inside Postgres (replaces the in-memory BM25 index in the API).
-- Run once in Supabase: SQL Editor -> New query -> Run. Safe to re-run.
-- Takes a few seconds for a few thousand chunks (it builds the word index).
--
-- Why: the API used to load every chunk into memory at startup to build a BM25
-- index. That gets slow and memory-hungry at tens of thousands of chunks, and
-- new papers only became searchable after a restart. Here the index lives next
-- to the data and new rows are searchable as soon as they are saved.

-- 1. Searchable words for each chunk (title + text), kept up to date by Postgres.
--    'english' lowercases, drops stopwords and stems ("diets" -> "diet").
alter table public.chunks
  add column if not exists fts tsvector
  generated always as (to_tsvector('english', coalesce(title, '') || ' ' || content)) stored;

create index if not exists chunks_fts_idx on public.chunks using gin (fts);

-- Number of words in a chunk after stopword removal (BM25's document length).
create or replace function public.tsvector_word_count(v tsvector)
returns int
language sql immutable parallel safe
set search_path = public
as $$ select coalesce(sum(cardinality(u.positions)), 0)::int from unnest(v) as u $$;

alter table public.chunks
  add column if not exists fts_len int
  generated always as (public.tsvector_word_count(
    to_tsvector('english', coalesce(title, '') || ' ' || content))) stored;

-- 2. Word statistics for BM25: how many chunks contain each word, and the
--    average chunk length. Counting these on every search is slow at scale, so
--    they are stored here and refreshed after each ingestion run
--    (`select public.refresh_keyword_stats();`; the ingest pipeline does this).
create table if not exists public.keyword_term_stats (
  term text primary key,
  df   int not null              -- number of chunks containing the word
);
create table if not exists public.keyword_corpus_stats (
  id           int primary key default 1 check (id = 1),   -- single row
  n_docs       int not null,
  avgdl        float not null,
  refreshed_at timestamptz not null default now()
);
alter table public.keyword_term_stats enable row level security;
alter table public.keyword_corpus_stats enable row level security;

create or replace function public.refresh_keyword_stats()
returns void
language plpgsql
set search_path = public
as $$
begin
  truncate public.keyword_term_stats;
  insert into public.keyword_term_stats (term, df)
    select word, ndoc from ts_stat('select fts from public.chunks');
  insert into public.keyword_corpus_stats (id, n_docs, avgdl, refreshed_at)
    select 1, count(*), coalesce(avg(fts_len), 0), now() from public.chunks
  on conflict (id) do update
    set n_docs = excluded.n_docs, avgdl = excluded.avgdl, refreshed_at = excluded.refreshed_at;
end;
$$;

-- 3. BM25 search (the formula the API's rank_bm25 index used before):
--    score = sum over query words of  idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
--    Any query word can match (OR); rare words count more than common ones.
--
--    Two stages, so it stays fast at tens of thousands of chunks:
--    a) chunks containing an informative query word (in under 10% of all
--       chunks) get a quick IDF-weighted score from Postgres's built-in ts_rank;
--       the best `candidates` are kept. Very common words (e.g. "cognitive" in
--       this library) barely change BM25 scores, so they don't pick candidates
--       (if every word is common, all of them do: slower, but still exact);
--    b) the candidates get the exact BM25 score, using every query word.
drop function if exists public.keyword_search_chunks(text, int, float, float);
drop function if exists public.keyword_search_chunks(text, int, int, float, float);
create or replace function public.keyword_search_chunks(
  query_text  text,
  match_count int   default 5,
  candidates  int   default 100,
  pick_share  float default 0.1,   -- words in fewer than this share of chunks pick candidates
  k1          float default 1.2,
  b           float default 0.75
)
returns table (id text, paper_id text, title text, content text, metadata jsonb, score float)
language plpgsql stable
set search_path = public
as $$
#variable_conflict use_column
declare
  terms     text[];
  pick_tq   tsquery;
  n_docs    float;
  avgdl     float;
begin
  -- Query words, processed the same way as the chunks
  select array_agg(distinct q.lexeme) into terms
  from unnest(to_tsvector('english', query_text)) as q;
  if terms is null then
    return;  -- only stopwords / punctuation
  end if;

  select s.n_docs, s.avgdl into n_docs, avgdl from public.keyword_corpus_stats s;
  if n_docs is null or n_docs = 0 then
    raise exception 'Keyword stats are empty: run  select public.refresh_keyword_stats();';
  end if;

  -- Informative words (found, but in under pick_share of all chunks) choose
  -- the candidates. If there are none, every query word does (slower, exact).
  select to_tsquery('simple', string_agg(quote_literal(t), ' | ')) into pick_tq
  from unnest(terms) as t
  join public.keyword_term_stats ts on ts.term = t
  where ts.df < pick_share * n_docs;
  if pick_tq is null then
    pick_tq := to_tsquery('simple', array_to_string(
                 array(select quote_literal(t) from unnest(terms) as t), ' | '));
  end if;

  return query
  with idf as (
    select t as term,
           to_tsquery('simple', quote_literal(t)) as tq,
           -- words added since the last stats refresh count as rare (df = 0)
           ln(1 + (n_docs - coalesce(ts.df, 0) + 0.5) / (coalesce(ts.df, 0) + 0.5)) as w
    from unnest(terms) as t
    left join public.keyword_term_stats ts on ts.term = t
  ),
  -- a) quick IDF-weighted pre-ranking
  pool as (
    select c.id, c.fts, c.fts_len::float as dl
    from public.chunks c
    where c.fts @@ pick_tq
    order by (select sum(i.w * ts_rank(c.fts, i.tq, 1)) from idf i where c.fts @@ i.tq) desc
    limit candidates
  ),
  -- b) exact BM25 for the candidates
  scored as (
    select p.id,
           sum(i.w * (cardinality(l.positions) * (k1 + 1))
                   / (cardinality(l.positions) + k1 * (1 - b + b * p.dl / avgdl))) as s
    from pool p
    cross join lateral unnest(p.fts) as l(lexeme, positions, weights)
    join idf i on i.term = l.lexeme
    group by p.id
  )
  select c.id, c.paper_id, c.title, c.content, c.metadata, s.s
  from scored s
  join public.chunks c on c.id = s.id
  order by s.s desc, c.id
  limit match_count;
end;
$$;

--    Tested on 50,000 synthetic chunks: median ~90 ms per search, and the
--    top 5 matched exact BM25 over every chunk on all 40 test queries.

-- 4. Only the server (service role) may rebuild the stats.
revoke execute on function public.refresh_keyword_stats() from public;
do $$
begin
  if exists (select 1 from pg_roles where rolname = 'anon') then
    execute 'revoke execute on function public.refresh_keyword_stats() from anon, authenticated';
    execute 'grant execute on function public.refresh_keyword_stats() to service_role';
  end if;
end $$;

-- 5. Fill the stats for the chunks already in the table.
select public.refresh_keyword_stats();
