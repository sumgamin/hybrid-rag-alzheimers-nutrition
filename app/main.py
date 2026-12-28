"""FastAPI app.

Run locally:   uvicorn app.main:app --reload
Docs:          http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .pipeline import DISCLAIMER, RAGPipeline

def setup_logging(log_dir: str | Path | None = None) -> None:
    """Log to the terminal and to logs/app.log (rotates at 2 MB, keeps 3 old files).

    The file lets errors be read later without copying them from the terminal.
    If the folder can't be written (e.g. a mounted folder with other permissions),
    logging continues in the terminal only instead of stopping the app.
    """
    log_dir = Path(log_dir or os.environ.get("LOG_DIR", "logs"))  # Docker sets LOG_DIR=/app/logs
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(getattr(h, "_rag_handler", False) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        console._rag_handler = True
        root.addHandler(console)
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(log_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        except OSError as exc:
            logging.getLogger("rag").warning("Can't write logs to %s (%s); logging to the terminal only.", log_dir, exc)
        else:
            file_handler.setFormatter(fmt)
            file_handler._rag_handler = True
            root.addHandler(file_handler)
            # uvicorn's own errors (tracebacks) go to the file too
            logging.getLogger("uvicorn.error").addHandler(file_handler)
    # Quiet per-request noise from HTTP libraries
    for name in ("httpx", "httpx2", "httpcore", "openai", "hpack"):
        logging.getLogger(name).setLevel(logging.WARNING)

setup_logging()

log = logging.getLogger("rag")


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Does the Mediterranean diet slow cognitive decline?"])
    rerank: bool | None = Field(None, description="LLM reranking on/off for this request; "
                                                  "leave empty to use the server default (RERANK).")


def _default_factory() -> RAGPipeline:
    from .factory import build_pipeline  # imported here so tests don't need real clients

    return build_pipeline(get_settings())


def create_app(pipeline_factory: Callable[[], RAGPipeline] = _default_factory) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Built once at startup: connects to Supabase and checks both searches are set up.
        app.state.pipeline = pipeline_factory()
        log.info("Pipeline ready: %d chunks in Supabase", app.state.pipeline.chunks_indexed)
        yield

    app = FastAPI(
        title="Hybrid RAG: Alzheimer's & Nutrition",
        description="Hybrid search (pgvector + BM25 + Reciprocal Rank Fusion + LLM reranking) over open-access "
                    "PubMed Central papers. " + DISCLAIMER,
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(Exception)
    async def upstream_error(request: Request, exc: Exception):
        # Don't leak details (or keys); the server log has the full error.
        log.exception("Request failed")
        return JSONResponse(status_code=502, content={"detail": f"Upstream error: {type(exc).__name__}"})

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health():
        pipeline: RAGPipeline = app.state.pipeline
        return {"status": "ok", "chunks_indexed": pipeline.chunks_indexed, **pipeline.info}

    @app.post("/v1/retrieve")
    def retrieve(body: Question):
        """Sub-queries and fused chunks, without calling the answer LLM (useful for debugging)."""
        pipeline: RAGPipeline = app.state.pipeline
        r = pipeline.retrieve(body.question, body.rerank)
        return {
            "sub_queries": r.queries,
            "results": [
                {"rank": i, "chunk_id": f.hit.id, "pmcid": f.hit.paper_id, "title": f.hit.title,
                 "section": f.hit.metadata.get("section", ""),
                 "rerank_score": r.rerank_scores.get(f.hit.id), "rrf_score": round(f.score, 5),
                 "found_by": sorted(r.found_by.get(f.hit.id, set())),
                 "matched_queries": len(f.ranks), "snippet": f.hit.content[:300]}
                for i, f in enumerate(r.results, start=1)
            ],
            "reranked": r.reranked,
            "timings_ms": {**r.timings, "retrieval": round(r.ms)},
            **({"warnings": r.warnings} if r.warnings else {}),
        }

    @app.post("/v1/ask")
    def ask(body: Question):
        """Answer a question from the papers, with numbered citations."""
        return app.state.pipeline.ask(body.question, body.rerank)

    return app


app = create_app()
