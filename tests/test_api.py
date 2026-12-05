"""The optional FastAPI service over the pipeline."""
from fastapi.testclient import TestClient

from ragevallab import __version__
from ragevallab.api import create_app
from ragevallab.data import EVAL_SET


def _client() -> TestClient:
    return TestClient(create_app())


def test_healthz():
    r = _client().get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": __version__}


def test_query_returns_answer_with_citations_and_ranking():
    q = EVAL_SET[0]["q"]                       # a query the demo corpus covers
    r = _client().post("/query", json={"query": q, "k": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == q
    assert "venus" in body["text"].lower()     # the extractive answer is the Venus chunk
    assert len(body["retrieved"]) == 4         # ranked chunk ids, k honoured
    assert body["citations"] == [body["retrieved"][0]] == ["venus#0"]


def test_query_rejects_empty_input():
    r = _client().post("/query", json={"query": "", "k": 4})
    assert r.status_code == 422                # min_length=1


def test_query_rejects_out_of_range_k():
    r = _client().post("/query", json={"query": "anything", "k": 999})
    assert r.status_code == 422                # k <= 20


def test_eval_works_with_no_body():
    r = _client().post("/eval")                   # a bare POST uses the default k
    assert r.status_code == 200
    assert r.json()["metrics"]["n_cases"] == 6.0


def test_eval_runs_the_suite_and_flags_the_planted_case():
    r = _client().post("/eval", json={"k": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["metrics"]["n_cases"] == 6.0
    assert body["metrics"]["faithfulness"] == 0.917
    # The planted hallucination must be flagged, and nothing else.
    assert body["metrics"]["flagged_cases"] == 1.0
    flagged = [c for c in body["cases"] if c["flagged"]]
    assert len(flagged) == 1 and "PLANTED" in flagged[0]["note"]
