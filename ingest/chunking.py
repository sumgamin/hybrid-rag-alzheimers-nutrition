"""Split papers into ~400-token chunks, one section at a time.

Each chunk gets an ID like "PMC1234567::c12". The same ID is used by the
vector store and by BM25, so Reciprocal Rank Fusion can recognise when both
retrievers found the same chunk.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .jats import Paper

ENCODING = "cl100k_base"  # tokenizer used by text-embedding-3-small
MIN_FRAGMENT_TOKENS = 25  # drop tiny leftover pieces at the end of a long section
MIN_SECTION_TOKENS = 8    # keep short sections (e.g. a brief Conclusion) unless they're near-empty


@dataclass
class Chunk:
    id: str
    paper_id: str
    title: str
    content: str
    metadata: dict

    def embedding_text(self) -> str:
        """Text sent to the embedding model.

        A short header (paper title + section) is added so each vector knows
        its context; BM25 and the LLM use the plain `content`.
        """
        return f"{self.title}\nSection: {self.metadata.get('section', '')}\n\n{self.content}"

    def to_row(self) -> dict:
        """Row for the Supabase `chunks` table."""
        return {
            "id": self.id,
            "paper_id": self.paper_id,
            "title": self.title,
            "content": self.content,
            "metadata": self.metadata,
        }


@lru_cache
def tiktoken_counter() -> Callable[[str], int]:
    """Count tokens exactly as OpenAI does (runs locally, no API call)."""
    import tiktoken

    enc = tiktoken.get_encoding(ENCODING)
    # disallowed_special=() treats text like "<|endoftext|>" as normal text
    # instead of raising an error.
    return lambda text: len(enc.encode(text, disallowed_special=()))


def chunk_paper(
    paper: Paper,
    chunk_tokens: int,
    chunk_overlap: int,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Chunk]:
    count = count_tokens or tiktoken_counter()
    # Tries to split on paragraphs, then lines, sentences, words, so chunks
    # end at natural boundaries. Sizes are measured in tokens.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_tokens,
        chunk_overlap=chunk_overlap,
        length_function=count,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",  # a sentence keeps its full stop
    )
    chunks: list[Chunk] = []
    for section in paper.sections:  # split within a section, never across
        pieces = splitter.split_text(section.text)
        minimum = MIN_FRAGMENT_TOKENS if len(pieces) > 1 else MIN_SECTION_TOKENS
        for piece in pieces:
            n_tokens = count(piece)
            if n_tokens < minimum:
                continue
            chunks.append(
                Chunk(
                    id=f"{paper.pmcid}::c{len(chunks)}",
                    paper_id=paper.pmcid,
                    title=paper.title,
                    content=piece,
                    metadata={
                        "section": section.name,
                        "section_type": section.section_type,
                        "year": paper.year,
                        "journal": paper.journal,
                        "doi": paper.doi,
                        "n_tokens": n_tokens,
                        "chunking": {"chunk_tokens": chunk_tokens, "chunk_overlap": chunk_overlap},
                    },
                )
            )
    return chunks
