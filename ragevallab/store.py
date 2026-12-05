"""Vector stores.

`InMemoryVectorStore` is the default, pure-Python backend used by the tests:
sparse cosine similarity over ``dict[str, float]`` vectors.

`PgVectorStore` persists DENSE vectors (lists of floats, for example from
`OpenAIEmbedder`) in Postgres with the pgvector extension. It is a standalone
store for your own code: `RagPipeline` always uses `InMemoryVectorStore`, and
its TF-IDF vectors are sparse dicts, which PgVectorStore refuses. psycopg is
imported lazily; the ``pgvector`` CI job exercises it against a real database,
and docker-compose.yml runs one locally.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple, Union

Vector = Union[Dict[str, float], Sequence[float]]


def _cosine_sparse(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    # iterate the smaller dict
    if len(a) > len(b):
        a, b = b, a
    dot = sum(w * b.get(t, 0.0) for t, w in a.items())
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _cosine_dense(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def cosine(a: Vector, b: Vector) -> float:
    if isinstance(a, dict):
        return _cosine_sparse(a, b)  # type: ignore[arg-type]
    return _cosine_dense(a, b)  # type: ignore[arg-type]


@dataclass
class Record:
    id: str
    text: str
    vector: Vector
    meta: dict = field(default_factory=dict)


class InMemoryVectorStore:
    """Brute-force cosine search. Fine for demos and eval datasets."""

    def __init__(self) -> None:
        self._records: List[Record] = []

    def add(self, id: str, text: str, vector: Vector, meta: dict | None = None) -> None:
        self._records.append(Record(id=id, text=text, vector=vector, meta=meta or {}))

    def __len__(self) -> int:
        return len(self._records)

    def search(self, query_vec: Vector, k: int = 4) -> List[Tuple[Record, float]]:
        scored = [(r, cosine(query_vec, r.vector)) for r in self._records]
        scored.sort(key=lambda rs: rs[1], reverse=True)
        return scored[: max(0, k)]


# Bump when the chunks-table shape changes. Recorded in schema_meta so an old
# database is detectable rather than silently mismatching a new code path, the
# zero-framework version of a migration version, exercised by the pgvector CI job.
SCHEMA_VERSION = 1


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")


class PgVectorStore:
    """Postgres + pgvector store for dense vectors. Requires ``psycopg`` and a live DB.

    Not used by ``RagPipeline``. Run ``docker compose up -d db`` (see docker-compose.yml)
    and pass the DSN yourself, for example
    ``PgVectorStore("postgresql://rag:rag@localhost:5432/rag", dim=1536)``. The ``pgvector``
    CI job exercises it against a real pgvector-enabled Postgres.

    ``table`` is interpolated into SQL (identifiers cannot be bound parameters), so it must
    be a plain identifier. Vectors must be ``dim`` finite floats.
    """

    def __init__(self, dsn: str, dim: int, table: str = "chunks") -> None:
        if not isinstance(table, str) or not _IDENT.fullmatch(table):
            raise ValueError("table must be a plain SQL identifier: a letter or underscore, "
                             "then letters, digits or underscores, at most 63 characters")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        import psycopg  # type: ignore

        self._conn = psycopg.connect(dsn, autocommit=True)
        self.table = table
        self.dim = dim
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"CREATE TABLE IF NOT EXISTS {table} ("
                f"  id TEXT PRIMARY KEY, text TEXT, meta JSONB,"
                f"  embedding vector({dim}))"
            )
            cur.execute(
                "CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value INT)"
            )
            cur.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('version', %s) "
                "ON CONFLICT (key) DO NOTHING",
                (SCHEMA_VERSION,),
            )

    def schema_version(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT value FROM schema_meta WHERE key = 'version'")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def _vec(self, values: Sequence[float]) -> str:
        """pgvector's text input form, e.g. ``[0.9,0.1,0.0]``.

        A bound Python list would arrive as a ``double precision[]``, and there
        is no ``vector <=> double precision[]`` operator, so the literal is sent
        as text and cast with ``::vector`` at the call site. No extra dependency
        (the `pgvector` adapter package) is needed for this.
        """
        if isinstance(values, dict):
            raise TypeError("PgVectorStore stores dense vectors (a list of floats); got a "
                            "sparse dict, which is what the TF-IDF pipeline produces")
        floats = [float(v) for v in values]
        if len(floats) != self.dim:
            raise ValueError(f"vector has {len(floats)} values; this store holds {self.dim}")
        if not all(math.isfinite(v) for v in floats):
            raise ValueError("vector has a NaN or infinite value")
        return "[" + ",".join(repr(v) for v in floats) + "]"

    def add(self, id: str, text: str, vector: Sequence[float], meta: dict | None = None) -> None:
        import json

        with self._conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO {self.table} (id, text, meta, embedding) "
                f"VALUES (%s, %s, %s, %s::vector) ON CONFLICT (id) DO NOTHING",
                (id, text, json.dumps(meta or {}), self._vec(vector)),
            )

    def search(self, query_vec: Sequence[float], k: int = 4):
        vec = self._vec(query_vec)
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT id, text, meta, 1 - (embedding <=> %s::vector) AS score "
                f"FROM {self.table} ORDER BY embedding <=> %s::vector LIMIT %s",
                (vec, vec, k),
            )
            rows = cur.fetchall()
        return [
            (Record(id=r[0], text=r[1], vector=[], meta=r[2] or {}), float(r[3]))
            for r in rows
        ]
