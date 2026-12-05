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


# ───────────── the key stays out of the log in every encoding a server might echo ─────────────

KEY = "k-SECRET-xyz/+=é"


def _encodings(key):
    import base64
    import urllib.parse
    b = key.encode()
    return [key, urllib.parse.quote(key), urllib.parse.quote(key, safe=""),
            urllib.parse.quote_plus(key), urllib.parse.quote(key).lower(),
            base64.b64encode(b).decode(), base64.urlsafe_b64encode(b).decode(),
            base64.b64encode(b).decode().rstrip("="),
            base64.b64encode(b"user:" + b).decode(), base64.b64encode(b"Bearer " + b).decode(),
            b.hex(), b.hex().upper()]


@pytest.mark.parametrize("enc", range(12))
def test_safe_redacts_the_key_in_every_encoding(enc):
    form = _encodings(KEY)[enc]
    out = post_run._safe(f"bad key Bearer%20{form} rest", KEY, limit=10_000)
    for f in _encodings(KEY):
        assert f not in out, (enc, out)
    # the long, distinctive core of the key never survives either
    assert "SECRET" not in out.upper().replace("[REDACTED]", "")


def test_safe_withholds_a_body_that_still_decodes_to_the_key():
    import urllib.parse
    double = urllib.parse.quote(urllib.parse.quote(KEY, safe=""), safe="")
    out = post_run._safe(f"echo {double}", KEY, limit=10_000)
    assert "SECRET" not in urllib.parse.unquote(urllib.parse.unquote(out))


def test_a_2xx_with_a_non_utf8_body_is_stored_once(monkeypatch, tmp_path, capsys):
    calls = []

    class Resp:
        status = 201

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"\xff\xfe not utf-8"

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        return Resp()

    monkeypatch.setattr(post_run.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(post_run.time, "sleep", lambda s: None)
    monkeypatch.setenv("EVAL_HISTORY_WRITE_KEY", "k")
    f = tmp_path / "run.json"
    f.write_text("{}")
    monkeypatch.setattr("sys.argv", ["post_run.py", "--url", "http://127.0.0.1:9", "--file", str(f)])
    assert post_run.main() == 0
    assert len(calls) == 1


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]", '"a string"'])
def test_post_run_bad_file_is_a_clean_error(monkeypatch, tmp_path, capsys, content):
    f = tmp_path / "run.json"
    if content is not None:
        f.write_text(content)
    monkeypatch.setattr("sys.argv", ["post_run.py", "--url", "http://127.0.0.1:9", "--file", str(f)])
    assert post_run.main() == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and "run.json" in err


def test_freshness_survives_deeply_nested_json(monkeypatch):
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"[" * 100_000 + b"]" * 100_000

    monkeypatch.setattr(fresh.urllib.request, "urlopen", lambda req, timeout=None: Resp())
    assert fresh.main(["--suite", "x", "--api", "https://example.invalid"]) == 1


@pytest.mark.parametrize("api", ["file:///etc", "ftp://x", "/tmp/x", "javascript:x"])
def test_freshness_only_reads_http(api, monkeypatch):
    monkeypatch.setattr(fresh.urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("must not open " + api))
    assert fresh.main(["--suite", "x", "--api", api]) != 0


def test_base64_redaction_holds_at_every_alignment_and_neighbour():
    import base64
    import random
    rng = random.Random(7)
    for _ in range(300):
        key = "".join(rng.choice("abcXYZ019-_/+=.") for _ in range(rng.randint(8, 40)))
        pre = bytes(rng.randrange(256) for _ in range(rng.randint(0, 5)))
        post = bytes(rng.randrange(256) for _ in range(rng.randint(0, 5)))
        for enc in (base64.b64encode, base64.urlsafe_b64encode):
            blob = enc(pre + key.encode() + post).decode()
            out = post_run._safe(blob, key, limit=10_000)
            assert "[redacted]" in out or "withheld" in out, (key, pre, post, blob)
