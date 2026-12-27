"""Build the real pipeline from settings (OpenAI + Supabase)."""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from supabase import create_client

from .config import Settings
from .pipeline import RAGPipeline, SubQueries
from .prompts import ANSWER_PROMPT, DECOMPOSE_PROMPT
from .retrievers import BM25Retriever, DenseRetriever, load_all_chunks


def build_pipeline(settings: Settings) -> RAGPipeline:
    client = create_client(settings.supabase_url, settings.supabase_service_key)
    embedder = OpenAIEmbeddings(
        model=settings.embed_model,
        dimensions=settings.embed_dim,  # must match the vectors in Supabase
        api_key=settings.openai_api_key,
        check_embedding_ctx_length=False,  # queries are short; skips a tokenizer download
    )
    llm = ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key)

    dense = DenseRetriever(client, embedder, settings.match_function, settings.dense_k)
    bm25 = BM25Retriever(load_all_chunks(client), settings.bm25_k)

    pipeline = RAGPipeline(
        dense=dense,
        bm25=bm25,
        decomposer=DECOMPOSE_PROMPT | llm.with_structured_output(SubQueries),
        answerer=ANSWER_PROMPT | llm | StrOutputParser(),
        num_subqueries=settings.num_subqueries,
        per_query_top=settings.per_query_top,
        final_top=settings.final_top,
        rrf_k=settings.rrf_k,
    )
    pipeline.info = {"llm_model": settings.llm_model, "embed_model": settings.embed_model,
                     "embed_dim": settings.embed_dim}
    return pipeline
