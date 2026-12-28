import app.factory as factory
from app.config import Settings


def test_build_pipeline_wiring(monkeypatch):
    seen = {}

    def fake_create_client(url, key, options=None):
        seen["http2"] = options.httpx_client._transport._pool._http2
        return object()

    monkeypatch.setattr(factory, "create_client", fake_create_client)
    class FakeKeyword:
        name = "bm25"

        def __init__(self, client, k):
            self.k = k

        def check(self):
            seen["checked"] = True
            return 1

        def count(self):
            return 1

        def search(self, q):
            return []

    monkeypatch.setattr(factory, "KeywordRetriever", FakeKeyword)
    s = Settings(_env_file=None, OPENAI_API_KEY="sk-test", SUPABASE_URL="https://abc.supabase.co/rest/v1/",
                 SUPABASE_SERVICE_KEY="k", EMBED_DIM=512)
    p = factory.build_pipeline(s)
    assert p.chunks_indexed == 1
    assert p.info == {"llm_model": "gpt-6-luna", "embed_model": "text-embedding-3-small", "embed_dim": 512,
                      "rerank_default": True, "max_per_paper": 2}
    assert p.reranker is not None and p.max_per_paper == 2
    assert p.per_query.steps__.keys() == {"dense", "bm25"}
    assert seen["http2"] is False  # HTTP/1.1 pool: avoids the shared HTTP/2 ReadError
    assert seen["checked"] is True  # startup verifies keyword search is set up
