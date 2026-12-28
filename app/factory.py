"""Build the real pipeline from settings (OpenAI + Supabase)."""
from __future__ import annotations

import httpx
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from supabase import ClientOptions, create_client

from .config import Settings
from .pipeline import RAGPipeline, SubQueries
from .prompts import ANSWER_PROMPT, DECOMPOSE_PROMPT
from .rerank import RERANK_PROMPT, LLMReranker, RerankScores
from .retrievers import DenseRetriever, KeywordRetriever


def make_http_client() -> httpx.Client:
    """HTTP/1.1 connection pool for Supabase.

    supabase-py defaults to one shared HTTP/2 connection. Our searches run in
    parallel threads, and sharing that connection caused random
    `ReadError: [Errno 35] Resource temporarily unavailable`. With HTTP/1.1 each
    thread gets its own pooled connection; idle ones are dropped after 30 s so
    we never reuse a connection the server already closed.
    """
    return httpx.Client(
        http2=False,
        timeout=httpx.Timeout(30.0, connect=10.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=30.0),
    )


def build_pipeline(settings: Settings) -> RAGPipeline:
    client = create_client(
        settings.supabase_url,
        settings.supabase_service_key,
        options=ClientOptions(httpx_client=make_http_client()),
    )
    embedder = OpenAIEmbeddings(
        model=settings.embed_model,
        dimensions=settings.embed_dim,  # must match the vectors in Supabase
        api_key=settings.openai_api_key,
        check_embedding_ctx_length=False,  # queries are short; skips a tokenizer download
    )
    llm = ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key)

    dense = DenseRetriever(client, embedder, settings.match_function, settings.dense_k)
    keyword = KeywordRetriever(client, settings.bm25_k)
    keyword.check()

    pipeline = RAGPipeline(
        dense=dense,
        keyword=keyword,
        decomposer=DECOMPOSE_PROMPT | llm.with_structured_output(SubQueries),
        answerer=ANSWER_PROMPT | llm | StrOutputParser(),
        num_subqueries=settings.num_subqueries,
        per_query_top=settings.per_query_top,
        final_top=settings.final_top,
        rrf_k=settings.rrf_k,
        reranker=LLMReranker(RERANK_PROMPT | llm.with_structured_output(RerankScores)),
        rerank_default=settings.rerank,
        rerank_candidates=settings.rerank_candidates,
        rerank_min_score=settings.rerank_min_score,
        max_per_paper=settings.max_per_paper,
    )
    pipeline.info = {"llm_model": settings.llm_model, "embed_model": settings.embed_model,
                     "embed_dim": settings.embed_dim, "rerank_default": settings.rerank,
                     "max_per_paper": settings.max_per_paper}
    return pipeline
