"""Hostile requests against the HTTP service: every bad input is a 4xx, never a 500."""
import json

import pytest
from fastapi.testclient import TestClient

from ragevallab import __version__
from ragevallab.api import create_app

# The documented limits (README, api.py). Literal here so a silent change to either is a failure.
MAX_QUERY_CHARS = 2000
MAX_BODY_BYTES = 64 * 1024

CLIENT = TestClient(create_app(), raise_server_exceptions=False)


def _post_raw(path, raw: bytes):
    return CLIENT.post(path, content=raw, headers={"content-type": "application/json"})


@pytest.mark.parametrize("k", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_k_is_422_not_500(k):
    r = _post_raw("/query", ('{"query":"hot","k":%s}' % k).encode())
    assert r.status_code == 422, r.text
    json.loads(r.text)                         # a valid JSON body, no NaN in it


@pytest.mark.parametrize("k", ['"4"', "true", "4.5", "null", "[4]", '{"v":4}'])
def test_k_must_be_a_real_integer(k):
    r = _post_raw("/query", ('{"query":"hot","k":%s}' % k).encode())
    assert r.status_code == 422, r.text


def test_lone_surrogate_query_is_422_not_500():
    r = _post_raw("/query", b'{"query":"\\ud800 venus","k":1}')
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("q", ["   ", "\t\n", "\u200b"])
def test_blank_query_is_rejected(q):
    r = CLIENT.post("/query", json={"query": q, "k": 2})
    assert r.status_code == 422, r.text


def test_query_length_is_capped():
    ok = CLIENT.post("/query", json={"query": "venus " * (MAX_QUERY_CHARS // 6), "k": 2})
    assert ok.status_code == 200
    r = CLIENT.post("/query", json={"query": "v" * (MAX_QUERY_CHARS + 1), "k": 2})
    assert r.status_code == 422


def test_oversized_body_is_413_before_parsing():
    r = _post_raw("/query", b'{"query":"' + b"a" * (MAX_BODY_BYTES + 10) + b'","k":2}')
    assert r.status_code == 413


def test_unknown_fields_are_rejected():
    r = CLIENT.post("/query", json={"query": "venus", "k": 2, "admin": True})
    assert r.status_code == 422


def test_validation_errors_do_not_echo_the_input():
    r = _post_raw("/query", b'{"query":"<script>x</script>","k":"zzz-secret"}')
    assert r.status_code == 422
    assert "zzz-secret" not in r.text


def test_malformed_json_is_422():
    assert _post_raw("/query", b'{"query": ').status_code == 422


def test_healthz_reports_the_package_version():
    r = CLIENT.get("/healthz")
    assert r.json() == {"status": "ok", "version": __version__}


def test_root_redirects_to_docs():
    r = CLIENT.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/docs"


@pytest.mark.parametrize("k", [0, 21, -1])
def test_eval_rejects_out_of_range_k(k):
    assert CLIENT.post("/eval", json={"k": k}).status_code == 422


def test_eval_is_deterministic_and_reuses_the_result():
    a = CLIENT.post("/eval", json={"k": 4}).json()
    b = CLIENT.post("/eval", json={"k": 4}).json()
    assert a == b
    assert a["metrics"]["flagged_cases"] == 1.0
    assert a["metrics"]["n_cases"] == 6.0


def test_off_topic_query_is_an_abstention_over_http():
    body = CLIENT.post("/query", json={"query": "Who won the 1998 World Cup?", "k": 2}).json()
    assert body["citations"] == [] and body["retrieved"] == []


# ───────────── nothing from the request is reflected, whatever its shape ─────────────

@pytest.mark.parametrize("raw", [
    b'{"query":"venus","<script>alert(1)</script>":1}',
    b'{"query":"venus","' + b"Z" * 60000 + b'":1}',
    b'{"query":"venus","k":"<b>x</b>"}',
    b'{"<img src=x>":1}',
])
def test_422_never_echoes_a_field_name_or_value(raw):
    r = _post_raw("/query", raw)
    assert r.status_code == 422, r.text
    assert "script" not in r.text and "ZZZZ" not in r.text and "<b>" not in r.text
    assert "img" not in r.text
    for err in r.json()["detail"]:
        assert err["loc"] in (["body"], ["body", "query"], ["body", "k"]), err


def test_a_chunked_body_over_the_limit_is_413():
    def gen():
        yield b'{"query":"'
        for _ in range(80):
            yield b"v" * 1024
        yield b'"}'
    r = CLIENT.post("/query", content=gen(), headers={"content-type": "application/json"})
    assert r.status_code == 413, (r.status_code, r.text[:200])


def test_a_small_chunked_body_still_works():
    def gen():
        yield b'{"query":"Which planet is the hottest?",'
        yield b'"k":2}'
    r = CLIENT.post("/query", content=gen(), headers={"content-type": "application/json"})
    assert r.status_code == 200, r.text
    assert r.json()["citations"] == ["venus#0"]


@pytest.mark.parametrize("raw", [
    b'{"query":"Who won the 1998 World Cup?","query":"Which planet is the hottest?"}',
    b'{"query":"venus","k":' + b"9" * 5000 + b"}",
    b"[" * 5000 + b"]" * 5000,
])
def test_ambiguous_or_pathological_json_is_422(raw):
    r = _post_raw("/query", raw)
    assert r.status_code == 422, (r.status_code, r.text[:200])


@pytest.mark.parametrize("q", ["\u3164", "\u2800\u2800", "\u0301\u0302", "\u115f\u1160 \uffa0"])
def test_visually_blank_queries_are_rejected(q):
    r = CLIENT.post("/query", json={"query": q})
    assert r.status_code == 422, r.text
