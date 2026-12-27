"""Reciprocal Rank Fusion (RRF).

Each list votes for its chunks: a chunk at rank r (1 = best) gets
1 / (k + r). Votes for the same chunk ID add up, so a chunk found by both
dense and BM25 search, or by several sub-queries, rises to the top. Only
ranks are used, so the very different score scales of BM25 and cosine
similarity don't matter. k (default 60) softens the gap between top ranks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .retrievers import Hit


@dataclass
class Fused:
    hit: Hit
    score: float
    # Where it came from, e.g. {"dense": 1, "bm25": 4} or {"q1": 2, "q3": 1}
    ranks: dict[str, int] = field(default_factory=dict)


def rrf(ranked_lists: dict[str, list[Hit]], k: int = 60) -> list[Fused]:
    """Fuse named ranked lists into one list, best first."""
    fused: dict[str, Fused] = {}
    for name, hits in ranked_lists.items():
        for rank, hit in enumerate(hits, start=1):
            item = fused.setdefault(hit.id, Fused(hit=hit, score=0.0))
            item.score += 1.0 / (k + rank)
            item.ranks[name] = rank
    # Ties: keep the order of first appearance (stable sort).
    return sorted(fused.values(), key=lambda f: f.score, reverse=True)
