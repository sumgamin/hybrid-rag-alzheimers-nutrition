from app.fusion import rrf
import pytest

from app.retrievers import DenseRetriever, Hit, KeywordRetriever


def H(i, text="", title="T"):
    return Hit(id=f"PMC1::c{i}", paper_id="PMC1", title=title, content=text, metadata={"section": "Results"})


# ---------------- RRF ----------------
def test_rrf_scores_and_shared_ids_rise():
    dense = [H(1), H(2), H(3)]
    bm25 = [H(3), H(4)]
    fused = rrf({"dense": dense, "bm25": bm25}, k=60)
    assert fused[0].hit.id == "PMC1::c3"  # found by both -> top
    assert fused[0].ranks == {"dense": 3, "bm25": 1}
    assert abs(fused[0].score - (1 / 63 + 1 / 61)) < 1e-12
    # c2 (dense #2) and c4 (bm25 #2) tie at 1/62: first seen stays first
    assert [f.hit.id for f in fused[1:]] == ["PMC1::c1", "PMC1::c2", "PMC1::c4"]


def test_rrf_keeps_distinct_chunks_from_same_page():
    # The old project's bug merged different chunks from the same page.
    fused = rrf({"bm25": [H(1), H(2)]})
    assert len(fused) == 2


# ---------------- Dense + keyword (Supabase) ----------------
class FakeQuery:
    def __init__(self, data):
        self.data = data

    def execute(self):
        return self


class FakeClient:
    def __init__(self, rows=None, n_chunks=0, rpc_error=None):
        self.rows, self.n, self.rpc_error = rows or [], n_chunks, rpc_error
        self.rpc_calls = []

    def rpc(self, fn, params):
        self.rpc_calls.append((fn, params))
        if self.rpc_error:
            raise self.rpc_error
        return FakeQuery(self.rows)

    def table(self, name):
        client = self

        class Q:
            def select(self, *_, count=None):
                return self

            def limit(self, _):
                return self

            def execute(self):
                self.count = client.n
                return self
        return Q()


class FakeEmbedder:
    def embed_query(self, text):
        return [0.5] * 8


def test_dense_calls_match_function_with_vector():
    client = FakeClient(rows=[{"id": "PMC1::c0", "paper_id": "PMC1", "title": "T", "content": "x",
                               "metadata": {"section": "Abstract"}, "similarity": 0.83}])
    out = DenseRetriever(client, FakeEmbedder(), "match_chunks_1536", k=5).search("diet")
    assert client.rpc_calls == [("match_chunks_1536", {"query_embedding": [0.5] * 8, "match_count": 5})]
    assert out[0].id == "PMC1::c0" and out[0].score == 0.83


def test_keyword_calls_postgres_bm25_function():
    client = FakeClient(rows=[{"id": "PMC2::c3", "paper_id": "PMC2", "title": "T", "content": "folate",
                               "metadata": {}, "score": 7.25}])
    out = KeywordRetriever(client, k=5).search("folate and dementia")
    assert client.rpc_calls == [("keyword_search_chunks", {"query_text": "folate and dementia", "match_count": 5})]
    assert out[0].id == "PMC2::c3" and out[0].score == 7.25


def test_keyword_check_reports_missing_setup():
    with pytest.raises(RuntimeError, match="Run ingestion"):
        KeywordRetriever(FakeClient(n_chunks=0), k=5).check()
    with pytest.raises(RuntimeError, match="sql/002_keyword_search.sql"):
        KeywordRetriever(FakeClient(n_chunks=10, rpc_error=ValueError("PGRST202 function not found")), k=5).check()
    assert KeywordRetriever(FakeClient(n_chunks=2908), k=5).check() == 2908
