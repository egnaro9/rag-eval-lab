"""Every SciFact number the README publishes, as an enforced test.

Until 2026-08-17 the README's headline BM25 number had no guard. Then only that one
number did: the tfidf, hybrid and hybrid+rerank rows, and bm25's recall, could all
move with CI green, and the README's argument that fusion and reranking do not help
here rests on exactly those rows. This test runs every strategy on the real SciFact
test split and compares it with the table AS WRITTEN in README.md, to the three
decimals the README prints, plus the prose numbers around it.

It is skipped when the dataset directory is absent, EXCEPT under CI, where the
workflow downloads SciFact (checksummed) first and absence is a hard error: a
benchmark claim whose proof silently skipped is the vacuous pass this repo exists
to catch.

Dataset: BEIR SciFact (CC BY-SA 4.0), 5,183 abstracts, 300 judged test claims.
"""
import os
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCIFACT = ROOT / "scifact"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _ci() -> bool:
    # GitHub sets CI=true. CI=0 or CI=false is someone saying "not CI", not the opposite.
    return os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")


if not SCIFACT.is_dir() and _ci():
    raise RuntimeError(
        "scifact/ is missing but CI is set. The benchmark test would skip and "
        "the suite would report green with the README's numbers unchecked. The "
        "workflow must download SciFact before pytest runs; see .github/workflows/ci.yml.")

needs_scifact = pytest.mark.skipif(
    not SCIFACT.is_dir(),
    reason="SciFact dataset not present (local dev only; absence is a hard "
           "error under CI). Fetch: BEIR scifact.zip -> ./scifact")


def test_ci_flag_parsing():
    old = os.environ.get("CI")
    try:
        for v, want in (("true", True), ("1", True), ("0", False), ("false", False), ("", False)):
            os.environ["CI"] = v
            assert _ci() is want, v
    finally:
        if old is None:
            os.environ.pop("CI", None)
        else:
            os.environ["CI"] = old


def _readme_table():
    m = re.search(r"<!-- scifact-table:start -->(.*?)<!-- scifact-table:end -->", README, re.S)
    assert m, "README is missing the scifact-table block"
    rows = {}
    for line in m.group(1).splitlines():
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"0\.\d{3}", cells[1] or ""):
            name = re.match(r"`([^`]+)`", cells[0])
            rows[name.group(1) if name else cells[0]] = (cells[1], cells[2])
    return rows


@pytest.fixture(scope="module")
def results():
    from ragevallab.benchmark import load_beir, run_benchmark

    data = load_beir(SCIFACT, split="test")
    # The four strategies the README publishes. `pipeline` (chunk-level) is not in the
    # table and is the slowest to index, so it is not rerun here.
    return data, {s: run_benchmark(data, k=10, strategy=s)
                  for s in ("tfidf", "bm25", "hybrid", "hybrid+rerank")}


@needs_scifact
def test_every_readme_table_row_matches_a_fresh_run(results):
    _, res = results
    table = _readme_table()
    assert set(table) == {"tfidf", "bm25", "hybrid", "hybrid+rerank"}, table
    for strategy, (ndcg, recall) in table.items():
        r = res[strategy]
        assert f"{r['ndcg@10']:.3f}" == ndcg, f"{strategy} nDCG@10: README {ndcg}, run {r['ndcg@10']}"
        assert recall == "" or f"{r['recall@10']:.3f}" == recall, \
            f"{strategy} recall@10: README {recall}, run {r['recall@10']}"


@needs_scifact
def test_bm25_matches_the_published_scifact_baseline(results):
    _, res = results
    ndcg = res["bm25"]["ndcg@10"]
    # Published BM25 on SciFact: 0.665. Two-sided on purpose: far above the
    # published number would mean the scorer is flattering us.
    assert 0.66 <= ndcg <= 0.68


@needs_scifact
def test_the_prose_numbers_around_the_table(results):
    from ragevallab.benchmark import load_beir  # noqa: F401
    data, res = results
    assert len(data.docs) == 5183 and "5,183" in README
    assert len(data.qrels) == 300 and "300" in README
    n_all = sum(1 for line in (SCIFACT / "queries.jsonl").open() if line.strip())
    assert n_all == 1109 and "1,109" in README
    p = res["bm25"]["precision@10"]
    assert f"precision@10 is {p:.3f}" in README, p
    rel = sum(len(v) for v in data.qrels.values()) / len(data.qrels)
    assert f"{rel:.2f} relevant documents per query" in README, rel
    ceiling = sum(min(len(v), 10) / 10 for v in data.qrels.values()) / len(data.qrels)
    assert f"ceiling is {ceiling:.3f}" in README, ceiling
