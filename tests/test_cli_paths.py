"""--out and --split are paths a user types; they must not surprise them."""
import json
import os
import stat

import pytest

from ragevallab.benchmark import load_beir
from ragevallab.cli import main


def test_eval_out_gets_normal_file_permissions(tmp_path):
    out = tmp_path / "run.json"
    old = os.umask(0o022)
    try:
        assert main(["eval", "--out", str(out)]) == 0
    finally:
        os.umask(old)
    assert stat.S_IMODE(out.stat().st_mode) == 0o644


def test_eval_refuses_a_symlink_to_a_directory(tmp_path, capsys):
    d = tmp_path / "d"
    d.mkdir()
    link = tmp_path / "link"
    link.symlink_to(d)
    assert main(["eval", "--out", str(link)]) == 2
    assert link.is_symlink() and d.is_dir()


@pytest.mark.parametrize("split", ["../../x", "a/b", "..", "", "test\x00"])
def test_split_is_a_name_not_a_path(tmp_path, split):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(json.dumps({"_id": "d1", "text": "x"}))
    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "x"}))
    with pytest.raises(ValueError, match="split"):
        load_beir(tmp_path, split=split)
