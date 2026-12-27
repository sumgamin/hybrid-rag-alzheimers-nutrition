"""The RAG pipeline.

question
  -> LLM splits it into sub-queries (+ the original question)
  -> for every query, in parallel: dense search + BM25 search, in parallel
  -> RRF per query (keep top 3), then RRF across queries (keep top 7)
  -> LLM answers from those chunks, citing them as [1]..[7]

Retrieval runs exactly once per request.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel
from pydantic import BaseModel, Field

from .fusion import Fused, rrf
from .prompts import format_context
from .retrievers import Retriever

log = logging.getLogger("rag")

DISCLAIMER = (
    "For research and educational purposes only. This is not medical advice; "
    "talk to a healthcare professional about diet or health decisions."
)
NO_RESULTS = "I couldn't find relevant information about that in the available papers."


class SubQueries(BaseModel):
    """Structured output for the decomposition step (no fragile JSON parsing)."""

    queries: list[str] = Field(description="Short, specific search queries")


@dataclass
class Retrieval:
    queries: list[str]
    results: list[Fused]
    found_by: dict[str, set[str]] = field(default_factory=dict)  # chunk id -> {"dense", "bm25"}
    ms: float = 0.0
    failed: int = 0   # searches that failed (results may be incomplete)
    total: int = 0    # searches attempted


def pmc_url(pmcid: str) -> str:
    return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"


class RAGPipeline:
    def __init__(
        self,
        dense: Retriever,
        bm25: Retriever,
        decomposer: Runnable,      # {"question", "n"} -> SubQueries
        answerer: Runnable,        # {"question", "context"} -> str
        num_subqueries: int = 4,
        per_query_top: int = 3,
        final_top: int = 7,
        rrf_k: int = 60,
    ):
        self.decomposer = decomposer
        self.answerer = answerer
        self.num_subqueries = num_subqueries
        self.per_query_top = per_query_top
        self.final_top = final_top
        self.rrf_k = rrf_k
        self.chunks_indexed = len(getattr(bm25, "hits", []))
        self.info: dict = {}  # model names etc., shown by /health
        self.dense = dense
        # Both retrievers run at the same time for each query (RunnableParallel);
        # .batch() then runs all queries at the same time (thread pool).
        self.per_query = RunnableParallel(
            {dense.name: RunnableLambda(self._safe(dense)), bm25.name: RunnableLambda(self._safe(bm25))}
        )

    @staticmethod
    def _safe(retriever: Retriever):
        """Graceful degradation: a failed search returns None instead of failing
        the whole request; the other searches still contribute results."""
        def search(query: str):
            try:
                return retriever.search(query)
            except Exception as exc:
                log.warning("%s search failed for %r: %s: %s", retriever.name, query[:80], type(exc).__name__, exc)
                return None
        return search

    # -- step 1 -------------------------------------------------------------
    def decompose(self, question: str) -> list[str]:
        """Original question first, then up to N distinct LLM sub-queries."""
        try:
            result = self.decomposer.invoke({"question": question, "n": self.num_subqueries})
            generated = result.queries if isinstance(result, SubQueries) else list(result)
        except Exception:
            generated = []  # if the LLM step fails, still search the original question
        queries, seen = [], set()
        for q in [question, *generated[: self.num_subqueries]]:
            q = " ".join(str(q).split())
            if q and q.lower() not in seen:
                seen.add(q.lower())
                queries.append(q)
        return queries

    # -- steps 2-3 ----------------------------------------------------------
    def retrieve(self, question: str) -> Retrieval:
        start = time.perf_counter()
        queries = self.decompose(question)
        prepare = getattr(self.dense, "prepare", None)
        if prepare:  # one batched embedding call for all queries
            try:
                prepare(queries)
            except Exception as exc:
                log.warning("Batch embedding failed (%s); embedding per query instead", type(exc).__name__)
        per_query_results = self.per_query.batch(queries)  # [{"dense": [...], "bm25": [...]}, ...]

        total = sum(len(r) for r in per_query_results)
        failed = sum(1 for r in per_query_results for hits in r.values() if hits is None)
        if failed == total:
            raise RuntimeError(f"All {total} searches failed")

        found_by: dict[str, set[str]] = {}
        per_query_top: dict[str, list] = {}
        for i, lists in enumerate(per_query_results):
            lists = {name: hits or [] for name, hits in lists.items()}
            for name, hits in lists.items():
                for h in hits:
                    found_by.setdefault(h.id, set()).add(name)
            fused = rrf(lists, self.rrf_k)[: self.per_query_top]
            per_query_top[f"q{i}"] = [f.hit for f in fused]

        final = rrf(per_query_top, self.rrf_k)[: self.final_top]
        return Retrieval(queries, final, found_by, (time.perf_counter() - start) * 1000, failed, total)

    # -- step 4 -------------------------------------------------------------
    def ask(self, question: str) -> dict:
        retrieval = self.retrieve(question)
        sources = [self._source(n, f, retrieval) for n, f in enumerate(retrieval.results, start=1)]

        start = time.perf_counter()
        if sources:
            answer = self.answerer.invoke(
                {"question": question, "context": format_context(sources)}
            ).strip()
        else:
            answer = NO_RESULTS
        gen_ms = (time.perf_counter() - start) * 1000
        log.info("ask | queries=%d sources=%d failed_searches=%d/%d retrieval=%dms generation=%dms | %s",
                 len(retrieval.queries), len(sources), retrieval.failed, retrieval.total,
                 retrieval.ms, gen_ms, question[:120])

        out = {
            "question": question,
            "answer": answer,
            "sources": [{k: v for k, v in s.items() if k != "text"} | {"snippet": s["text"][:300]} for s in sources],
            "sub_queries": retrieval.queries,
            "timings_ms": {"retrieval": round(retrieval.ms), "generation": round(gen_ms)},
            "disclaimer": DISCLAIMER,
        }
        if retrieval.failed:
            out["warnings"] = [f"{retrieval.failed} of {retrieval.total} searches failed; results may be incomplete."]
        return out

    def _source(self, n: int, fused: Fused, retrieval: Retrieval) -> dict:
        h = fused.hit
        return {
            "n": n,
            "chunk_id": h.id,
            "pmcid": h.paper_id,
            "title": h.title,
            "section": h.metadata.get("section", ""),
            "year": h.metadata.get("year"),
            "url": pmc_url(h.paper_id),
            "rrf_score": round(fused.score, 5),
            "found_by": sorted(retrieval.found_by.get(h.id, set())),
            "matched_queries": len(fused.ranks),
            "text": h.content,
        }
