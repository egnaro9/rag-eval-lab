"""PgVectorStore guards, checked offline with a fake psycopg connection.

PgVectorStore holds DENSE vectors. The pipeline's TF-IDF vectors are sparse dicts, and passing
one used to fail deep in the vector literal with "could not convert string to float: 'mercury'".
"""
import math
import sys
import types

import pytest


class _Cur:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.log.append((sql, params))

    def fetchone(self):
        return (1,)

    def fetchall(self):
        return []


class _Conn:
    def __init__(self):
        self.log = []

    def cursor(self):
        return _Cur(self.log)


@pytest.fixture
def store_cls(monkeypatch):
    fake = types.ModuleType("psycopg")
    fake.connect = lambda dsn, autocommit=True: _Conn()
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    from ragevallab.store import PgVectorStore
    return PgVectorStore


def test_a_sparse_vector_is_a_clear_type_error(store_cls):
    s = store_cls("postgresql://x", dim=3)
    with pytest.raises(TypeError, match="dense"):
        s.add("a", "alpha", {"mercury": 0.5})


@pytest.mark.parametrize("vec", [[0.1, math.nan, 0.2], [0.1, math.inf, 0.2], [0.1, 0.2]])
def test_non_finite_or_wrong_length_vectors_are_refused(store_cls, vec):
    s = store_cls("postgresql://x", dim=3)
    with pytest.raises(ValueError):
        s.add("a", "alpha", vec)
    with pytest.raises(ValueError):
        s.search(vec)


@pytest.mark.parametrize("table", ["chunks; DROP TABLE users; --", "a b", "1abc", "", "x" * 64])
def test_table_name_must_be_a_plain_identifier(store_cls, table):
    with pytest.raises(ValueError):
        store_cls("postgresql://x", dim=3, table=table)


def test_a_good_store_still_builds_its_sql(store_cls):
    s = store_cls("postgresql://x", dim=3, table="chunks_2")
    s.add("a", "alpha", [1.0, 0.0, 0.0])
    assert any("INSERT INTO chunks_2" in sql for sql, _ in s._conn.log)


def test_the_pipeline_does_not_claim_a_pgvector_mode():
    import pathlib
    readme = (pathlib.Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "Drop in" not in readme and "backend-agnostic" not in readme
    assert "export DATABASE_URL" not in readme
