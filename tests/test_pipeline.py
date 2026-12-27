import time

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.main import create_app
from app.pipeline import NO_RESULTS, RAGPipeline, SubQueries
from app.retrievers import Hit


def H(i, paper="PMC1"):
    return Hit(id=f"{paper}::c{i}", paper_id=paper, title=f"Paper {paper}", content=f"text of chunk {i}",
               metadata={"section": "Results", "year": 2024})


class FakeRetriever:
    def __init__(self, name, results_by_query, delay=0.0):
        self.name, self.results, self.delay = name, results_by_query, delay
        self.hits = [h for hs in results_by_query.values() for h in hs]
        self.seen = []

    def search(self, query):
        time.sleep(self.delay)
        self.seen.append(query)
        return self.results.get(query, [])


def make_pipeline(sub_queries=("q one", "q two"), delay=0.0, decomposer=None, answer="Answer [1]."):
    q = "Does diet help?"
    dense = FakeRetriever("dense", {q: [H(1), H(2)], "q one": [H(3), H(1)], "q two": [H(4)]}, delay)
    bm25 = FakeRetriever("bm25", {q: [H(1)], "q one": [H(5)], "q two": [H(4), H(6)]}, delay)
    decomposer = decomposer or RunnableLambda(lambda x: SubQueries(queries=list(sub_queries)))
    answerer = RunnableLambda(lambda x: answer)
    return RAGPipeline(dense, bm25, decomposer, answerer, num_subqueries=4, per_query_top=3, final_top=7), dense, bm25


def test_original_question_searched_first_and_duplicates_removed():
    p, *_ = make_pipeline(sub_queries=["q one", "Q ONE", "  q   two "])
    assert p.decompose("Does diet help?") == ["Does diet help?", "q one", "q two"]


def test_decomposition_failure_falls_back_to_question():
    def boom(_):
        raise RuntimeError("LLM returned garbage")
    p, *_ = make_pipeline(decomposer=RunnableLambda(boom))
    assert p.decompose("Does diet help?") == ["Does diet help?"]


def test_two_stage_fusion_and_provenance():
    p, dense, bm25 = make_pipeline()
    r = p.retrieve("Does diet help?")
    ids = [f.hit.id for f in r.results]
    # c1: found by dense+bm25 for q0 and dense for q1 -> best overall
    assert ids[0] == "PMC1::c1"
    assert r.found_by["PMC1::c1"] == {"dense", "bm25"}
    assert r.found_by["PMC1::c5"] == {"bm25"}
    assert len(ids) == len(set(ids)) <= 7
    # each retriever searched every query exactly once (no double retrieval)
    assert sorted(dense.seen) == sorted(bm25.seen) == sorted(["Does diet help?", "q one", "q two"])


def test_retrieval_runs_in_parallel():
    # 3 queries x 2 retrievers x 0.3s = 1.8s if run one after another
    p, *_ = make_pipeline(delay=0.3)
    start = time.perf_counter()
    p.retrieve("Does diet help?")
    assert time.perf_counter() - start < 1.0


def test_ask_returns_cited_sources_and_disclaimer():
    p, *_ = make_pipeline()
    out = p.ask("Does diet help?")
    assert out["answer"] == "Answer [1]."
    s1 = out["sources"][0]
    assert s1["n"] == 1 and s1["pmcid"] == "PMC1" and s1["url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"
    assert s1["found_by"] == ["bm25", "dense"] and "text" not in s1 and s1["snippet"]
    assert out["sub_queries"][0] == "Does diet help?" and "not medical advice" in out["disclaimer"]


def test_ask_with_no_results_skips_llm():
    p, *_ = make_pipeline(sub_queries=[], answer="SHOULD NOT BE CALLED")
    out = p.ask("Something unrelated?")
    assert out["answer"] == NO_RESULTS and out["sources"] == []


# ---------------- API ----------------
def client(pipeline):
    return TestClient(create_app(lambda: pipeline))


def test_api_health_ask_and_retrieve():
    p, *_ = make_pipeline()
    p.info = {"llm_model": "fake"}
    with client(p) as c:
        assert c.get("/health").json() == {"status": "ok", "chunks_indexed": 4, "llm_model": "fake"}
        ask = c.post("/v1/ask", json={"question": "Does diet help?"}).json()
        assert ask["answer"] == "Answer [1]." and ask["sources"]
        ret = c.post("/v1/retrieve", json={"question": "Does diet help?"}).json()
        assert ret["results"][0]["chunk_id"] == "PMC1::c1" and ret["results"][0]["found_by"] == ["bm25", "dense"]


def test_api_validates_question_and_hides_errors():
    p, *_ = make_pipeline()
    with client(p) as c:
        assert c.post("/v1/ask", json={"question": "x"}).status_code == 422
    p.answerer = RunnableLambda(lambda x: (_ for _ in ()).throw(ConnectionError("secret-key-in-message")))
    with TestClient(create_app(lambda: p), raise_server_exceptions=False) as c:
        r = c.post("/v1/ask", json={"question": "Does diet help?"})
        assert r.status_code == 502 and "secret" not in r.text
