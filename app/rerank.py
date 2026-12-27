"""LLM reranking: score each candidate chunk for how well it answers the question.

RRF only merges rankings; it can't tell whether a chunk actually answers the
question. The reranker reads the question and every candidate together and
gives each a 0-10 score, so result chunks beat background, methods sections
and off-topic passages.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from .retrievers import Hit, with_retry

RERANK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rank research-paper excerpts by how useful each one is for answering "
            "the user's question. Score every excerpt from 0 to 10:\n"
            "9-10: directly answers the question with findings (results, effect sizes, conclusions).\n"
            "6-8: relevant findings that answer part of the question.\n"
            "3-5: related background or context, but no direct findings on the question.\n"
            "0-2: off-topic, or only methods, search strategy, table/figure descriptions "
            "or study design with no findings.\n"
            "Judge only by the excerpt text. Return a score for every excerpt id.",
        ),
        ("human", "Question: {question}\n\nExcerpts:\n\n{passages}"),
    ]
)


class PassageScore(BaseModel):
    id: int = Field(description="Excerpt id")
    score: int = Field(ge=0, le=10, description="Usefulness for answering the question, 0-10")


class RerankScores(BaseModel):
    scores: list[PassageScore]


def format_passages(hits: list[Hit], max_chars: int = 2000) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        section = h.metadata.get("section", "")
        blocks.append(f"<excerpt id={i}>\n{h.title} - {section}\n{h.content[:max_chars]}\n</excerpt>")
    return "\n\n".join(blocks)


class LLMReranker:
    def __init__(self, chain: Runnable):
        self.chain = chain  # {"question", "passages"} -> RerankScores

    def score(self, question: str, hits: list[Hit]) -> dict[str, int]:
        """chunk id -> score (0-10). Excerpts the LLM skipped get 0."""
        if not hits:
            return {}
        result = with_retry(lambda: self.chain.invoke({"question": question, "passages": format_passages(hits)}))
        by_pos = {s.id: s.score for s in result.scores}
        return {h.id: by_pos.get(i, 0) for i, h in enumerate(hits, start=1)}
