"""LLM reranking and the per-paper cap."""
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.main import create_app
from app.pipeline import NO_RESULTS, RAGPipeline, SubQueries
from app.rerank import LLMReranker, PassageScore, RerankScores, format_passages
from app.retrievers import Hit
from tests.test_pipeline import FakeRetriever


def H(i, paper):
    return Hit(id=f"{paper}::c{i}", paper_id=paper, title=f"Paper {paper}", content=f"chunk {i} of {paper}",
               metadata={"section": "Results"})


Q = "Does diet help?"
# One paper (PMCA) dominates both retrievers, like the Parkinson's review did.
DENSE = {Q: [H(1, "PMCA"), H(2, "PMCA"), H(3, "PMCA"), H(1, "PMCB"), H(1, "PMCC")]}
BM25 = {Q: [H(2, "PMCA"), H(4, "PMCA"), H(1, "PMCC"), H(1, "PMCD")]}


def scorer(scores_by_id, calls=None):
    """Fake reranker chain that scores by chunk id."""
    def run(x):
        if calls is not None:
            calls.append(x)
        ids = [line.split("\n")[0] for line in x["passages"].split("<excerpt id=")[1:]]
        out = []
        for block in x["passages"].split("<excerpt id=")[1:]:
            pos = int(block.split(">")[0])
            content = block.split("\n")[2]
            out.append(PassageScore(id=pos, score=scores_by_id.get(content, 5)))
        return RerankScores(scores=out)
    return RunnableLambda(run)


def make(reranker=None, rerank_default=True, max_per_paper=2, final_top=7, min_score=2):
    return RAGPipeline(
        FakeRetriever("dense", DENSE), FakeRetriever("bm25", BM25),
        RunnableLambda(lambda x: SubQueries(queries=[])), RunnableLambda(lambda x: "Answer [1]."),
        final_top=final_top, reranker=reranker, rerank_default=rerank_default,
        rerank_min_score=min_score, max_per_paper=max_per_paper,
    )


def test_per_paper_cap_without_reranker():
    p = make()
    p.per_query_top = 10  # one query here; real runs pool 5 queries x 3
    r = p.retrieve(Q)
    papers = [f.hit.paper_id for f in r.results]
    assert papers.count("PMCA") == 2
    assert {"PMCB", "PMCC", "PMCD"} <= set(papers)
    assert not r.reranked and "rerank" not in r.timings


def test_no_cap_when_zero():
    p = make(max_per_paper=0)
    p.per_query_top = 10
    assert [f.hit.paper_id for f in p.retrieve(Q).results].count("PMCA") == 4


def test_reranker_orders_by_score_and_drops_low_scores():
    scores = {"chunk 1 of PMCD": 10, "chunk 1 of PMCB": 9, "chunk 4 of PMCA": 8, "chunk 1 of PMCA": 1}
    r = make(LLMReranker(scorer(scores))).retrieve(Q)
    ids = [f.hit.id for f in r.results]
    assert ids[:3] == ["PMCD::c1", "PMCB::c1", "PMCA::c4"]
    assert "PMCA::c1" not in ids                          # scored 1 < min 2
    assert [f.hit.paper_id for f in r.results].count("PMCA") <= 2
    assert r.reranked and r.rerank_scores["PMCD::c1"] == 10 and "rerank" in r.timings


def test_reranker_sees_whole_pool_not_just_top3_per_query():
    calls = []
    make(LLMReranker(scorer({}, calls))).retrieve(Q)
    assert calls[0]["passages"].count("<excerpt id=") == 7   # all unique hits, not 3


def test_request_can_turn_reranking_off():
    calls = []
    r = make(LLMReranker(scorer({}, calls))).retrieve(Q, rerank=False)
    assert not r.reranked and calls == []


def test_reranker_failure_falls_back_to_rrf():
    def boom(_):
        raise ValueError("bad structured output")
    r = make(LLMReranker(RunnableLambda(boom))).retrieve(Q)
    assert r.results and not r.reranked
    assert r.warnings == ["Reranking failed; results are in RRF order."]


def test_everything_irrelevant_gives_no_results_answer():
    scores = {f"chunk {i} of {p}": 0 for i in range(1, 5) for p in ["PMCA", "PMCB", "PMCC", "PMCD"]}
    out = make(LLMReranker(scorer(scores))).ask(Q)
    assert out["sources"] == [] and out["answer"] == NO_RESULTS


def test_format_passages_numbers_from_one():
    text = format_passages([H(1, "PMCA"), H(2, "PMCB")])
    assert "<excerpt id=1>" in text and "<excerpt id=2>" in text


def test_api_rerank_flag_and_scores_in_response():
    p = make(LLMReranker(scorer({"chunk 1 of PMCD": 10})))
    with TestClient(create_app(lambda: p)) as client:
        on = client.post("/v1/ask", json={"question": Q}).json()
        off = client.post("/v1/ask", json={"question": Q, "rerank": False}).json()
    assert on["reranked"] is True and on["sources"][0]["pmcid"] == "PMCD"
    assert on["sources"][0]["rerank_score"] == 10 and "rerank" in on["timings_ms"]
    assert off["reranked"] is False and off["sources"][0]["rerank_score"] is None
