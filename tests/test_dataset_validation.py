"""Malformed BEIR input must fail loudly, never come out as a plausible number with exit 0."""
import json

import pytest

from ragevallab.benchmark import DatasetError, docs_from_chunks, load_beir, run_benchmark
from ragevallab.cli import main


def _beir(root, docs, queries, qrels):
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in docs))
    (root / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    (root / "qrels" / "test.tsv").write_text(qrels)
    return root


DOCS = [{"_id": "d#1", "title": "Venus heat", "text": "Venus is hot."},
        {"_id": "d2", "title": "Mars", "text": "Mars is red and cold."}]
QUERIES = [{"_id": "q1", "text": "venus heat"}]


def test_doc_ids_containing_hash_survive_the_chunk_collapse():
    assert docs_from_chunks(["d#1#0", "d#1#1", "d2#0"]) == ["d#1", "d2"]


def test_pipeline_and_bm25_agree_on_a_hash_id(tmp_path):
    data = load_beir(_beir(tmp_path, DOCS, QUERIES, "query-id\tcorpus-id\tscore\nq1\td#1\t1\n"))
    for s in ("pipeline", "bm25"):
        assert run_benchmark(data, k=10, strategy=s)["ndcg@10"] == 1.0, s


@pytest.mark.parametrize("qrels", [
    "query-id\tcorpus-id\tscore\n",                       # header only
    "query-id\tcorpus-id\tscore\nq1\td#1\t0\n",            # every score is 0
])
def test_zero_judged_queries_is_an_error(tmp_path, qrels, capsys):
    root = _beir(tmp_path, DOCS, QUERIES, qrels)
    with pytest.raises(DatasetError, match="judged"):
        load_beir(root)
    assert main(["benchmark", "--data", str(root), "--strategy", "bm25",
                 "--out", str(tmp_path / "o.json")]) != 0
    assert not (tmp_path / "o.json").exists()


def test_a_judged_query_missing_from_queries_is_an_error(tmp_path):
    root = _beir(tmp_path, DOCS, QUERIES,
                 "query-id\tcorpus-id\tscore\nq1\td#1\t1\nq9\td2\t1\n")
    with pytest.raises(DatasetError, match="q9"):
        load_beir(root)


@pytest.mark.parametrize("q", [
    {"_id": "q1", "text": None},
    {"_id": None, "text": "venus heat"},
    {"_id": "q1", "text": ""},
    {"_id": "q1", "text": 7},
    {"_id": True, "text": "venus"},
])
def test_null_or_non_text_queries_are_refused(tmp_path, q):
    root = _beir(tmp_path, DOCS, [q], "query-id\tcorpus-id\tscore\nq1\td#1\t1\n")
    with pytest.raises(DatasetError):
        load_beir(root)


@pytest.mark.parametrize("d", [{"_id": None, "text": "x"}, {"_id": "", "text": "x"},
                               {"_id": False, "text": "x"}, {"_id": "d3", "text": 5}])
def test_null_or_odd_document_ids_and_text_are_refused(tmp_path, d):
    root = _beir(tmp_path, DOCS + [d], QUERIES, "query-id\tcorpus-id\tscore\nq1\td#1\t1\n")
    with pytest.raises(DatasetError):
        load_beir(root)


def test_qrels_error_names_the_real_file_line(tmp_path):
    root = _beir(tmp_path, DOCS, QUERIES, "query-id\tcorpus-id\tscore\nq1\td#1\t1\nq1\td2\tx\n")
    with pytest.raises(DatasetError, match="line 3"):
        load_beir(root)
