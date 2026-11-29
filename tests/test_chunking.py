from ingest.chunking import chunk_paper
from ingest.jats import Paper, Section


def words(text: str) -> int:
    """Stand-in tokenizer for tests: 1 word = 1 token (real runs use tiktoken)."""
    return len(text.split())


def _paper() -> Paper:
    sentences = " ".join(f"Sentence number {i} about diet and memory." for i in range(60))  # ~420 words
    return Paper(
        pmcid="PMC1",
        title="Test paper",
        year=2024,
        sections=[
            Section("Results", "Results", sentences),
            Section("Discussion", "Discussion", "Short but long enough discussion " * 8),
            Section("Conclusion", "Conclusion", "Diet quality was associated with slower cognitive decline in older adults."),
            Section("Tiny", "Other", "Too short."),
        ],
    )


def test_short_whole_section_is_kept():
    chunks = chunk_paper(_paper(), chunk_tokens=100, chunk_overlap=15, count_tokens=words)
    conclusion = [c for c in chunks if c.metadata["section"] == "Conclusion"]
    assert len(conclusion) == 1 and conclusion[0].content.startswith("Diet quality")


def test_chunks_respect_size_and_ids():
    chunks = chunk_paper(_paper(), chunk_tokens=100, chunk_overlap=15, count_tokens=words)
    assert len(chunks) > 3
    assert [c.id for c in chunks] == [f"PMC1::c{i}" for i in range(len(chunks))]
    assert all(words(c.content) <= 100 for c in chunks)


def test_sections_never_mixed_and_tiny_dropped():
    chunks = chunk_paper(_paper(), chunk_tokens=100, chunk_overlap=15, count_tokens=words)
    sections = [c.metadata["section"] for c in chunks]
    assert "Tiny" not in sections  # near-empty section dropped
    # chunks follow section order, and Results chunks contain no Discussion text
    order = ["Results", "Discussion", "Conclusion"]
    assert sections == sorted(sections, key=order.index)
    assert all("discussion" not in c.content for c in chunks if c.metadata["section"] == "Results")


def test_neighbouring_chunks_overlap():
    chunks = [c for c in chunk_paper(_paper(), 100, 15, count_tokens=words)
              if c.metadata["section"] == "Results"]
    for a, b in zip(chunks, chunks[1:]):
        tail = set(a.content.split()[-10:])
        assert tail & set(b.content.split()[:20]), "expected overlapping text"


def test_metadata_and_embedding_text():
    c = chunk_paper(_paper(), 100, 15, count_tokens=words)[0]
    assert c.metadata["chunking"] == {"chunk_tokens": 100, "chunk_overlap": 15}
    assert c.metadata["section_type"] == "Results" and c.metadata["year"] == 2024
    assert c.embedding_text().startswith("Test paper\nSection: Results\n\n")
    assert c.to_row()["id"] == c.id
