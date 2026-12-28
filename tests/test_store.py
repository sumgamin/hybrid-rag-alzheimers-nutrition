import pytest

from ingest.chunking import Chunk
from ingest.store import embed_and_upload, upload_chunks


class FakeQuery:
    def __init__(self, table, rows=None):
        self.table, self.rows = table, rows

    def execute(self):
        if self.rows is not None:  # upsert
            self.table.calls.append(len(self.rows))
            for r in self.rows:
                key = r.get("id") or r.get("chunk_id")
                self.table.data[key] = r
            return self
        self.data = [{"chunk_id": k} for k in list(self.table.data)[self.start : self.end + 1]]
        return self

    def range(self, start, end):
        self.start, self.end = start, end
        return self


class FakeTable:
    def __init__(self):
        self.data, self.calls = {}, []

    def upsert(self, rows):
        return FakeQuery(self, rows)

    def select(self, _cols):
        return FakeQuery(self)


class FakeSupabase:
    def __init__(self):
        self.tables = {}
        self.rpcs = []

    def table(self, name):
        return self.tables.setdefault(name, FakeTable())

    def rpc(self, fn, params=None):
        self.rpcs.append(fn)
        return type("R", (), {"execute": lambda self: self})()


class FakeEmbedder:
    def __init__(self, dim):
        self.dim, self.seen = dim, 0

    def embed_documents(self, texts):
        self.seen += len(texts)
        return [[0.1] * self.dim for _ in texts]


def _chunks(n):
    return [Chunk(f"PMC1::c{i}", "PMC1", "T", f"text {i}", {"section": "Results"}) for i in range(n)]


def test_upload_batches():
    db = FakeSupabase()
    assert upload_chunks(db, _chunks(250)) == 250
    assert db.table("chunks").calls == [100, 100, 50]
    assert db.rpcs == ["refresh_keyword_stats"]  # BM25 word stats rebuilt once, after all batches


def test_embed_skips_existing_vectors():
    db, emb = FakeSupabase(), FakeEmbedder(8)
    assert embed_and_upload(db, emb, _chunks(5), "chunk_embeddings_8", 8) == 5
    assert embed_and_upload(db, emb, _chunks(7), "chunk_embeddings_8", 8) == 2  # only the new ones
    assert emb.seen == 7
    assert len(db.table("chunk_embeddings_8").data) == 7


def test_wrong_dimension_is_rejected():
    with pytest.raises(ValueError, match="EMBED_DIM"):
        embed_and_upload(FakeSupabase(), FakeEmbedder(4), _chunks(2), "chunk_embeddings_8", 8)
