from pathlib import Path

import ingest.__main__ as cli
import ingest.pmc as pmc
import ingest.store as store
from app.config import Settings
from ingest.pmc import spread_order

SAMPLE = (Path(__file__).parent / "fixtures" / "sample_articleset.xml").read_bytes()


def _settings(**kw):
    return Settings(_env_file=None, OPENAI_API_KEY="x", SUPABASE_URL="u",
                    SUPABASE_SERVICE_KEY="k", NCBI_EMAIL="me@example.com", **kw)


def test_spread_order_covers_whole_range():
    ids = [str(i) for i in range(1000)]  # PMC order: newest first
    order = spread_order(ids, 10)
    assert order[:10] == ["0", "100", "200", "300", "400", "500", "600", "700", "800", "900"]
    assert sorted(order, key=int) == ids  # nothing lost: the rest are backups


def test_spread_order_small_list_unchanged():
    assert spread_order(["a", "b"], 10) == ["a", "b"]


def test_query_requires_topic_in_title():
    q = _settings().pmc_query
    assert "alzheimer*[ti]" in q and "dementia[ti]" in q and "open access[filter]" in q
    assert "diet*[ti]" in q and "cognit*[ti]" not in q  # nutrition in title; no broad cognit*


class FakePMC:
    def __init__(self, *a, **kw):
        self.fetched = []

    def search(self, query, min_year, retmax=None):
        return ["1111111", "2222222"], 2

    def fetch_xml(self, ids):
        self.fetched.append(ids)
        return SAMPLE  # 1 full-text paper + 1 abstract-only record


def test_download_saves_full_text_and_reset_clears(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pmc, "PMCClient", FakePMC)
    cli.cmd_download(_settings(MAX_PAPERS=5))
    assert [p.name for p in (tmp_path / "data/papers").iterdir()] == ["PMC1111111.json"]
    out = capsys.readouterr().out
    assert "Papers per year: 2023: 1" in out and "Mediterranean diet" in out

    deleted = []

    class FakeDelete:
        def neq(self, col, val):
            deleted.append((col, val))
            return self

        def execute(self):
            return self

    class FakeClient:
        def table(self, name):
            assert name == "chunks"
            return type("T", (), {"delete": lambda self: FakeDelete()})()

        def rpc(self, fn, params=None):
            deleted.append(fn)
            return FakeDelete()

    monkeypatch.setattr(store, "make_supabase", lambda *a: FakeClient())
    cli.cmd_reset(_settings(), yes=True)
    assert not (tmp_path / "data").exists()
    assert deleted == [("id", ""), "refresh_keyword_stats"]  # keyword stats reset too


def test_supabase_url_is_normalised():
    for raw in ["https://abc.supabase.co", "https://abc.supabase.co/",
                "https://abc.supabase.co/rest/v1", "https://abc.supabase.co/rest/v1/"]:
        assert Settings(_env_file=None, OPENAI_API_KEY="x", SUPABASE_URL=raw,
                        SUPABASE_SERVICE_KEY="k").supabase_url == "https://abc.supabase.co"
