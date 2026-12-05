"""The CLI fails with a one-line reason and exit 2, never a traceback, and never half-writes."""
import json
import os
import subprocess
import sys

import pytest

from ragevallab.cli import main


def _beir(root, corpus_lines, qrels="query-id\tcorpus-id\tscore\nq1\td1\t1\n"):
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    (root / "corpus.jsonl").write_text("\n".join(corpus_lines))
    (root / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "venus heat"}))
    (root / "qrels" / "test.tsv").write_text(qrels)
    return root


GOOD = [json.dumps({"_id": "d1", "title": "Venus", "text": "Venus heat."}),
        json.dumps({"_id": "d2", "title": "Mars", "text": "Mars is red."})]


@pytest.mark.parametrize("k", ["0", "-1", "nan", "1.5", "x"])
def test_eval_rejects_a_bad_k(k, capsys):
    with pytest.raises(SystemExit) as e:
        main(["eval", "--k", k, "--out", os.devnull])
    assert e.value.code == 2


def test_benchmark_rejects_a_bad_k_and_strategy(tmp_path):
    d = _beir(tmp_path / "d", GOOD)
    for argv in (["--k", "-3"], ["--strategy", "BM25"]):
        with pytest.raises(SystemExit) as e:
            main(["benchmark", "--data", str(d), *argv])
        assert e.value.code == 2


def test_no_subcommand_prints_help_and_fails(capsys):
    assert main([]) == 1
    assert "usage" in capsys.readouterr().out


def _run(*argv, cwd=None):
    return subprocess.run([sys.executable, "-m", "ragevallab.cli", *argv],
                          capture_output=True, text=True, cwd=cwd)


@pytest.mark.parametrize("bad", ["dir", "missing_parent"])
def test_unwritable_out_is_a_clean_error(tmp_path, bad):
    out = tmp_path if bad == "dir" else tmp_path / "no" / "such" / "x.json"
    r = _run("eval", "--out", str(out))
    assert r.returncode == 2
    assert "Traceback" not in r.stderr and "error:" in r.stderr


@pytest.mark.parametrize("corpus", [
    ["{not json"],
    [json.dumps({"title": "no id"})],
    [json.dumps({"_id": "d1", "text": "a"}), json.dumps({"_id": "d1", "text": "b"})],
    [],
])
def test_malformed_dataset_is_a_clean_error(tmp_path, corpus):
    d = _beir(tmp_path / "d", corpus)
    r = _run("benchmark", "--data", str(d))
    assert r.returncode == 2, r.stdout + r.stderr
    assert "Traceback" not in r.stderr and "corpus.jsonl" in r.stderr


def test_non_integer_qrel_score_is_a_clean_error(tmp_path):
    d = _beir(tmp_path / "d", GOOD, qrels="query-id\tcorpus-id\tscore\nq1\td1\t1.0\n")
    r = _run("benchmark", "--data", str(d))
    assert r.returncode == 2 and "Traceback" not in r.stderr and "test.tsv" in r.stderr


def test_non_utf8_corpus_is_a_clean_error(tmp_path):
    d = _beir(tmp_path / "d", GOOD)
    (d / "corpus.jsonl").write_bytes(b'{"_id":"d1","text":"\xff\xfe"}\n')
    r = _run("benchmark", "--data", str(d))
    assert r.returncode == 2 and "Traceback" not in r.stderr


def test_missing_dataset_is_a_clean_error(tmp_path):
    r = _run("benchmark", "--data", str(tmp_path / "nope"))
    assert r.returncode == 2 and "Traceback" not in r.stderr


def test_benchmark_checks_out_before_spending_the_run(tmp_path):
    d = _beir(tmp_path / "d", GOOD)
    r = _run("benchmark", "--data", str(d), "--out", str(tmp_path))
    assert r.returncode == 2
    assert "loaded" not in r.stdout, "it computed the benchmark before finding --out unusable"


def test_eval_write_is_atomic_and_does_not_follow_symlinks(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    link = tmp_path / "link.json"
    link.symlink_to(victim)
    r = _run("eval", "--out", str(link))
    assert r.returncode == 0, r.stderr
    assert victim.read_text() == "keep me"
    assert not link.is_symlink() and json.loads(link.read_text())["metrics"]["n_cases"] == 6.0
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".link.json")]


def test_table_mode_output_has_no_carriage_returns(tmp_path):
    # Raw bytes: text mode would translate the \r into a newline and hide it.
    d = _beir(tmp_path / "d", GOOD)
    r = subprocess.run([sys.executable, "-m", "ragevallab.cli", "benchmark", "--data", str(d),
                        "--strategy", "all"], capture_output=True)
    assert r.returncode == 0, r.stderr
    assert b"\r" not in r.stdout
    rows = [l for l in r.stdout.decode().splitlines() if l.startswith("  bm25 ")]
    assert rows, r.stdout
