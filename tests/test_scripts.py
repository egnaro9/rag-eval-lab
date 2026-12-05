"""The CI helper scripts fail closed and keep secrets out of logs."""
import datetime as dt
import importlib.util
import math
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fresh = _load("check_archive_freshness")
post_run = _load("post_run")
NOW = dt.datetime(2026, 12, 5, 12, 0, tzinfo=dt.timezone.utc)


def _row(created):
    return [{"name": "rag-eval-lab", "created_at": created}]


def test_a_recent_row_is_fresh():
    assert fresh.verdict(_row("2026-12-04T12:00:00Z"), "rag-eval-lab", 3.0, NOW)[0] is True


def test_a_stale_row_is_not_fresh():
    assert fresh.verdict(_row("2026-11-20T12:00:00Z"), "rag-eval-lab", 3.0, NOW)[0] is False


def test_a_row_from_the_future_is_not_fresh():
    assert fresh.verdict(_row("2099-01-01T00:00:00Z"), "rag-eval-lab", 3.0, NOW)[0] is False


@pytest.mark.parametrize("payload", [
    None, 42, "runs", [1, 2], {"runs": "x"}, _row(None), _row(17), _row("yesterday"),
    _row("2026-12-04T12:00:00"),                 # naive: no zone, cannot be compared honestly
])
def test_malformed_archives_fail_closed_without_raising(payload):
    ok, msg = fresh.verdict(payload, "rag-eval-lab", 3.0, NOW)
    assert ok is False and msg


@pytest.mark.parametrize("v", ["nan", "inf", "-1", "0"])
def test_max_age_must_be_finite_and_positive(v):
    with pytest.raises(SystemExit) as e:
        fresh.parse_args(["--suite", "x", "--max-age-days", v])
    assert e.value.code == 2


def test_post_run_accepts_any_2xx_and_does_not_retry(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_post(url, key, payload):
        calls.append(1)
        return 200, '{"id": "r1"}'

    monkeypatch.setattr(post_run, "post", fake_post)
    monkeypatch.setenv("EVAL_HISTORY_WRITE_KEY", "k-secret-123")
    f = tmp_path / "run.json"
    f.write_text("{}")
    monkeypatch.setattr("sys.argv", ["post_run.py", "--url", "http://127.0.0.1:9", "--file", str(f)])
    assert post_run.main() == 0
    assert calls == [1]


def test_post_run_never_prints_the_key_even_if_the_server_echoes_it(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("EVAL_HISTORY_WRITE_KEY", "k-secret-123")
    monkeypatch.setattr(post_run, "post", lambda u, k, p: (403, f"bad key {k} " + "x" * 5000))
    f = tmp_path / "run.json"
    f.write_text("{}")
    monkeypatch.setattr("sys.argv", ["post_run.py", "--url", "http://127.0.0.1:9", "--file", str(f)])
    assert post_run.main() == 1
    out = capsys.readouterr()
    assert "k-secret-123" not in out.out + out.err
    assert len(out.err) < 1000


def test_post_run_docstring_does_not_claim_db_mode_skips():
    assert "Exits 0 and does nothing when neither a key nor a DATABASE_URL" not in post_run.__doc__


def test_db_errors_never_print_the_connection_string(monkeypatch, capsys):
    import sys
    import types
    dsn = "postgresql://rag:hunter2-pw@db.example:5432/rag"
    monkeypatch.setenv("DATABASE_URL", dsn)

    def boom(url):
        raise RuntimeError(f"could not parse {url} (password hunter2-pw)")

    fake = {"evalhistory": types.ModuleType("evalhistory"),
            "evalhistory.app": types.SimpleNamespace(ingest=None),
            "evalhistory.db": types.SimpleNamespace(make_engine=boom),
            "evalhistory.schemas": types.SimpleNamespace(RunIn=None),
            "sqlalchemy": types.ModuleType("sqlalchemy"),
            "sqlalchemy.orm": types.SimpleNamespace(Session=None)}
    for k, v in fake.items():
        monkeypatch.setitem(sys.modules, k, v)
    assert post_run.write_direct({}) == 1
    out = capsys.readouterr()
    assert "hunter2-pw" not in out.out + out.err
    assert "db.example" not in out.out + out.err
