"""FastAPI app.

Run locally:   uvicorn app.main:app --reload
Docs:          http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .pipeline import DISCLAIMER, RAGPipeline

logging.basicConfig(level=logging.INFO)

log = logging.getLogger("rag")


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Does the Mediterranean diet slow cognitive decline?"])


def _default_factory() -> RAGPipeline:
    from .factory import build_pipeline  # imported here so tests don't need real clients

    return build_pipeline(get_settings())


def create_app(pipeline_factory: Callable[[], RAGPipeline] = _default_factory) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Built once at startup: connects to Supabase and loads the BM25 index.
        app.state.pipeline = pipeline_factory()
        log.info("Pipeline ready: %d chunks indexed", app.state.pipeline.chunks_indexed)
        yield

    app = FastAPI(
        title="Hybrid RAG: Alzheimer's & Nutrition",
        description="Hybrid search (pgvector + BM25 + Reciprocal Rank Fusion) over open-access "
                    "PubMed Central papers. " + DISCLAIMER,
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(Exception)
    async def upstream_error(request: Request, exc: Exception):
        # Don't leak details (or keys); the server log has the full error.
        log.exception("Request failed")
        return JSONResponse(status_code=502, content={"detail": f"Upstream error: {type(exc).__name__}"})

    @app.get("/health")
    def health():
        pipeline: RAGPipeline = app.state.pipeline
        return {"status": "ok", "chunks_indexed": pipeline.chunks_indexed, **pipeline.info}

    @app.post("/v1/retrieve")
    def retrieve(body: Question):
        """Sub-queries and fused chunks, without calling the answer LLM (useful for debugging)."""
        pipeline: RAGPipeline = app.state.pipeline
        r = pipeline.retrieve(body.question)
        return {
            "sub_queries": r.queries,
            "results": [
                {"rank": i, "chunk_id": f.hit.id, "pmcid": f.hit.paper_id, "title": f.hit.title,
                 "section": f.hit.metadata.get("section", ""), "rrf_score": round(f.score, 5),
                 "found_by": sorted(r.found_by.get(f.hit.id, set())),
                 "matched_queries": len(f.ranks), "snippet": f.hit.content[:300]}
                for i, f in enumerate(r.results, start=1)
            ],
            "timings_ms": {"retrieval": round(r.ms)},
        }

    @app.post("/v1/ask")
    def ask(body: Question):
        """Answer a question from the papers, with numbered citations."""
        return app.state.pipeline.ask(body.question)

    return app


app = create_app()
