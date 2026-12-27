from app.fusion import rrf
from app.retrievers import BM25Retriever, DenseRetriever, Hit, load_all_chunks, tokenize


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


# ---------------- BM25 ----------------
def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("The effect of Omega-3 on Alzheimer's!") == ["effect", "omega", "alzheimer"]


def test_bm25_ranks_keyword_matches():
    hits = [H(1, "vitamin d deficiency and dementia risk"), H(2, "mediterranean diet slows cognitive decline"),
            H(3, "exercise and sleep in older adults")]
    r = BM25Retriever(hits, k=2)
    out = r.search("Mediterranean diet and cognition")
    assert out[0].id == "PMC1::c2" and out[0].score > 0
    assert all(h.id != "PMC1::c3" for h in out)  # no matching terms -> not returned
    assert r.search("the and of") == []          # only stopwords


def test_bm25_requires_chunks():
    import pytest
    with pytest.raises(ValueError, match="Run ingestion"):
        BM25Retriever([], k=5)


# ---------------- Dense + loading ----------------
class FakeQuery:
    def __init__(self, data):
        self.data = data

    def execute(self):
        return self


class FakeClient:
    def __init__(self, rows=None, n_chunks=0):
        self.rows, self.n = rows or [], n_chunks
        self.rpc_calls = []

    def rpc(self, fn, params):
        self.rpc_calls.append((fn, params))
        return FakeQuery(self.rows)

    def table(self, name):
        client = self

        class Q:
            def select(self, *_):
                return self

            def order(self, *_):
                return self

            def range(self, a, b):
                return FakeQuery([{"id": f"PMC1::c{i}", "paper_id": "PMC1", "title": "T", "content": "x",
                                   "metadata": {}} for i in range(a, min(b + 1, client.n))])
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


def test_load_all_chunks_pages_through_table():
    hits = load_all_chunks(FakeClient(n_chunks=2500), page_size=1000)
    assert len(hits) == 2500 and len({h.id for h in hits}) == 2500
