"""The RAG pipeline.

question
  -> LLM splits it into sub-queries (+ the original question)
  -> for every query, in parallel: dense search + BM25 keyword search (both in Supabase)
  -> RRF per query, then RRF across queries
  -> rerank on:  ~20 candidates -> LLM scores each 0-10 -> best first
     rerank off: RRF order (top 3 per query)
  -> at most 2 chunks per paper, keep top 7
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
from .rerank import LLMReranker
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
    reranked: bool = False
    rerank_scores: dict[str, int] = field(default_factory=dict)  # chunk id -> 0-10
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def pmc_url(pmcid: str) -> str:
    return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"


class RAGPipeline:
    def __init__(
        self,
        dense: Retriever,
        keyword: Retriever,
        decomposer: Runnable,      # {"question", "n"} -> SubQueries
        answerer: Runnable,        # {"question", "context"} -> str
        num_subqueries: int = 4,
        per_query_top: int = 3,
        final_top: int = 7,
        rrf_k: int = 60,
        reranker: LLMReranker | None = None,
        rerank_default: bool = True,
        rerank_candidates: int = 20,
        rerank_min_score: int = 2,
        max_per_paper: int = 2,  # 0 = no limit
    ):
        self.reranker = reranker
        self.rerank_default = rerank_default
        self.rerank_candidates = rerank_candidates
        self.rerank_min_score = rerank_min_score
        self.max_per_paper = max_per_paper
        self.decomposer = decomposer
        self.answerer = answerer
        self.num_subqueries = num_subqueries
        self.per_query_top = per_query_top
        self.final_top = final_top
        self.rrf_k = rrf_k
        self.info: dict = {}  # model names etc., shown by /health
        self.dense = dense
        # Both retrievers run at the same time for each query (RunnableParallel);
        # .batch() then runs all queries at the same time (thread pool).
        self.per_query = RunnableParallel(
            {dense.name: RunnableLambda(self._safe(dense)), keyword.name: RunnableLambda(self._safe(keyword))}
        )
        self.keyword = keyword

    @property
    def chunks_indexed(self) -> int:
        """Chunks in the library right now (grows as new papers are ingested)."""
        count = getattr(self.keyword, "count", None)
        if count:
            try:
                return count()
            except Exception as exc:
                log.warning("Chunk count failed: %s", type(exc).__name__)
                return -1
        return len(getattr(self.keyword, "hits", []))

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

    # -- steps 2-4 ----------------------------------------------------------
    def retrieve(self, question: str, rerank: bool | None = None) -> Retrieval:
        start = time.perf_counter()
        use_rerank = self.reranker is not None and (self.rerank_default if rerank is None else rerank)
        warnings: list[str] = []

        queries = self.decompose(question)
        t_decompose = time.perf_counter()

        prepare = getattr(self.dense, "prepare", None)
        if prepare:  # one batched embedding call for all queries
            try:
                prepare(queries)
            except Exception as exc:
                log.warning("Batch embedding failed (%s); embedding per query instead", type(exc).__name__)
        per_query_results = self.per_query.batch(queries)  # [{"dense": [...], "bm25": [...]}, ...]
        t_search = time.perf_counter()

        total = sum(len(r) for r in per_query_results)
        failed = sum(1 for r in per_query_results for hits in r.values() if hits is None)
        if failed == total:
            raise RuntimeError(f"All {total} searches failed")
        if failed:
            warnings.append(f"{failed} of {total} searches failed; results may be incomplete.")

        # With reranking, keep every hit per query so the reranker sees a wider pool.
        keep = None if use_rerank else self.per_query_top
        found_by: dict[str, set[str]] = {}
        per_query_top: dict[str, list] = {}
        for i, lists in enumerate(per_query_results):
            lists = {name: hits or [] for name, hits in lists.items()}
            for name, hits in lists.items():
                for h in hits:
                    found_by.setdefault(h.id, set()).add(name)
            fused = rrf(lists, self.rrf_k)[:keep]
            per_query_top[f"q{i}"] = [f.hit for f in fused]
        pool = rrf(per_query_top, self.rrf_k)

        scores: dict[str, int] = {}
        reranked = False
        if use_rerank:
            pool = pool[: self.rerank_candidates]
            try:
                scores = self.reranker.score(question, [f.hit for f in pool])
                order = {f.hit.id: i for i, f in enumerate(pool)}
                # Best score first; RRF order breaks ties.
                pool = sorted(pool, key=lambda f: (-scores[f.hit.id], order[f.hit.id]))
                pool = [f for f in pool if scores[f.hit.id] >= self.rerank_min_score]
                reranked = True
            except Exception as exc:
                log.warning("Rerank failed (%s: %s); using RRF order", type(exc).__name__, exc)
                warnings.append("Reranking failed; results are in RRF order.")
        t_rerank = time.perf_counter()

        final = self._cap_per_paper(pool)[: self.final_top]
        ms = lambda a, b: round((b - a) * 1000)  # noqa: E731
        timings = {"decompose": ms(start, t_decompose), "search": ms(t_decompose, t_search)}
        if use_rerank:
            timings["rerank"] = ms(t_search, t_rerank)
        return Retrieval(queries, final, found_by, (time.perf_counter() - start) * 1000, failed, total,
                         reranked, scores, timings, warnings)

    def _cap_per_paper(self, fused: list[Fused]) -> list[Fused]:
        """Keep at most max_per_paper chunks from any one paper, so one long
        review can't fill every slot."""
        if not self.max_per_paper:
            return fused
        counts: dict[str, int] = {}
        kept = []
        for f in fused:
            paper = f.hit.paper_id
            if counts.get(paper, 0) < self.max_per_paper:
                counts[paper] = counts.get(paper, 0) + 1
                kept.append(f)
        return kept

    # -- step 4 -------------------------------------------------------------
    def ask(self, question: str, rerank: bool | None = None) -> dict:
        retrieval = self.retrieve(question, rerank)
        sources = [self._source(n, f, retrieval) for n, f in enumerate(retrieval.results, start=1)]

        start = time.perf_counter()
        if sources:
            answer = self.answerer.invoke(
                {"question": question, "context": format_context(sources)}
            ).strip()
        else:
            answer = NO_RESULTS
        gen_ms = (time.perf_counter() - start) * 1000
        log.info("ask | rerank=%s queries=%d sources=%d papers=%d failed_searches=%d/%d %s generation=%dms | %s",
                 "on" if retrieval.reranked else "off", len(retrieval.queries), len(sources),
                 len({s["pmcid"] for s in sources}), retrieval.failed, retrieval.total,
                 " ".join(f"{k}={v}ms" for k, v in retrieval.timings.items()), gen_ms, question[:120])

        out = {
            "question": question,
            "answer": answer,
            "sources": [{k: v for k, v in s.items() if k != "text"} | {"snippet": s["text"][:300]} for s in sources],
            "sub_queries": retrieval.queries,
            "reranked": retrieval.reranked,
            "timings_ms": {**retrieval.timings, "retrieval": round(retrieval.ms), "generation": round(gen_ms)},
            "disclaimer": DISCLAIMER,
        }
        if retrieval.warnings:
            out["warnings"] = retrieval.warnings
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
            "rerank_score": retrieval.rerank_scores.get(h.id),
            "rrf_score": round(fused.score, 5),
            "found_by": sorted(retrieval.found_by.get(h.id, set())),
            "matched_queries": len(fused.ranks),
            "text": h.content,
        }
