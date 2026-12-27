"""Retries, graceful degradation, batched embeddings and file logging."""
import logging

import httpx
import pytest

from app.main import setup_logging
from app.retrievers import DenseRetriever, with_retry
from tests.test_pipeline import FakeRetriever, H, make_pipeline


class FlakyRetriever(FakeRetriever):
    """Fails for one specific query, works for the others."""

    def __init__(self, *a, fail_on=None, **kw):
        super().__init__(*a, **kw)
        self.fail_on = fail_on

    def search(self, query):
        if self.fail_on is None or query == self.fail_on:
            raise httpx.ReadError("[Errno 35] Resource temporarily unavailable")
        return super().search(query)


def test_retry_recovers_from_one_transient_error():
    calls = []

    def fn():
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadError("dropped")
        return "ok"

    assert with_retry(fn, delay=0) == "ok" and len(calls) == 2


def test_retry_gives_up_and_does_not_retry_other_errors():
    with pytest.raises(httpx.ReadError):
        with_retry(lambda: (_ for _ in ()).throw(httpx.ReadError("x")), attempts=2, delay=0)
    calls = []

    def bad():
        calls.append(1)
        raise ValueError("bug, not network")

    with pytest.raises(ValueError):
        with_retry(bad, delay=0)
    assert len(calls) == 1


def test_one_failed_search_does_not_fail_the_request():
    p, dense, bm25 = make_pipeline()
    p2_dense = FlakyRetriever("dense", dense.results, fail_on="q one")
    p.__init__(p2_dense, bm25, p.decomposer, p.answerer, 4, 3, 7)
    out = p.ask("Does diet help?")
    assert out["sources"]
    assert out["warnings"] == ["1 of 6 searches failed; results may be incomplete."]


def test_all_searches_failing_raises():
    p, dense, bm25 = make_pipeline()
    p.__init__(FlakyRetriever("dense", {}), FlakyRetriever("bm25", {}), p.decomposer, p.answerer, 4, 3, 7)
    with pytest.raises(RuntimeError, match="All 6 searches failed"):
        p.retrieve("Does diet help?")


class FakeEmbedder:
    def __init__(self):
        self.batch_calls, self.single_calls = [], []

    def embed_documents(self, texts):
        self.batch_calls.append(list(texts))
        return [[float(len(t))] for t in texts]

    def embed_query(self, text):
        self.single_calls.append(text)
        return [float(len(text))]


class FakeRPC:
    def __init__(self):
        self.vectors = []

    def rpc(self, fn, params):
        self.vectors.append(params["query_embedding"])
        return self

    def execute(self):
        return type("R", (), {"data": [{"id": "PMC1::c1", "paper_id": "PMC1", "content": "x", "similarity": 0.9}]})()


def test_queries_embedded_in_one_batched_call():
    emb, rpc = FakeEmbedder(), FakeRPC()
    dense = DenseRetriever(rpc, emb, "match_chunks_1536", k=5)
    p, _, bm25 = make_pipeline()
    p.__init__(dense, bm25, p.decomposer, p.answerer, 4, 3, 7)
    p.retrieve("Does diet help?")
    assert emb.batch_calls == [["Does diet help?", "q one", "q two"]]
    assert emb.single_calls == []
    assert sorted(rpc.vectors) == sorted([[15.0], [5.0], [5.0]])


def test_log_file_is_written(tmp_path):
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        for h in [h for h in root.handlers if h.__class__.__name__ == "RotatingFileHandler"]:
            root.removeHandler(h)
        setup_logging(tmp_path / "logs")
        logging.getLogger("rag").warning("dense search failed for 'x'")
        for h in root.handlers:
            h.flush()
        assert "dense search failed" in (tmp_path / "logs" / "app.log").read_text()
    finally:
        for h in list(root.handlers):
            if h not in before:
                root.removeHandler(h)
        for h in before:
            if h not in root.handlers:
                root.addHandler(h)
