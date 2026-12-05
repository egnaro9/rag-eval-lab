"""The README's eval output, headline and API limits are checked against the code that makes them.

Each test reads the number from the README as written, so editing the README (or the code)
without the other turns this red.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from ragevallab import api

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _output_block() -> list[str]:
    m = re.search(r"Output \(abridged\):\s*```\n(.*?)```", README, re.S)
    assert m, "README lost its eval Output block"
    return [l for l in m.group(1).splitlines() if l.strip()]


def _cli_lines(tmp) -> list[str]:
    r = subprocess.run([sys.executable, "-m", "ragevallab.cli", "eval", "--out", str(tmp / "e.json")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_every_line_of_the_readme_output_block_is_what_the_cli_prints(tmp_path):
    """`...` in a README line stands for text it abridged; everything else must match exactly."""
    cli = _cli_lines(tmp_path)
    for line in _output_block():
        pat = ".*".join(re.escape(part) for part in line.split("..."))
        assert any(re.fullmatch(pat, c) for c in cli), f"README line not in CLI output: {line!r}"


def test_the_output_block_covers_every_metric():
    keys = {l.split(":")[0].strip() for l in _output_block() if re.match(r"\s+\S+: [\d.]+$", l)}
    assert keys == {"precision@k", "recall@k", "citation_rate", "faithfulness",
                    "flagged_cases", "n_cases"}


def _scifact_bm25() -> str:
    m = re.search(r"\|\s*\*\*`bm25`\*\*\s*\|\s*\*\*([\d.]+)\*\*", README)
    assert m, "README SciFact table lost its bm25 row"
    return m.group(1)


def _published() -> str:
    m = re.search(r"Published reference: BM25 on SciFact, nDCG@10 ([\d.]+)", README)
    assert m, "README lost its published reference line"
    return m.group(1)


def test_headline_numbers_are_the_table_and_the_reference():
    pairs = re.findall(r"\((\d\.\d{3}) vs (\d\.\d{3})\)", README)
    assert pairs, "README lost its headline comparison"
    for ours, theirs in pairs:
        assert ours == _scifact_bm25(), ours
        assert theirs == _published(), theirs
    for n in re.findall(r"published BM25 baseline \((\d\.\d{3})\)", README):
        assert n == _published()


def test_api_limits_in_the_readme_are_the_code():
    fields = api.QueryIn.model_fields
    k_meta = {type(m).__name__: m for m in fields["k"].metadata}
    lo, hi = k_meta["Ge"].ge, k_meta["Le"].le
    q_max = [m.max_length for m in fields["query"].metadata if hasattr(m, "max_length")][0]
    assert q_max == api.MAX_QUERY_CHARS
    m = re.search(r"`query` is 1 to ([\d,]+) characters", README)
    assert m and int(m.group(1).replace(",", "")) == api.MAX_QUERY_CHARS
    m = re.search(r"`k` is a JSON integer from (\d+) to (\d+)", README)
    assert m and (int(m.group(1)), int(m.group(2))) == (lo, hi)
    m = re.search(r"a body over (\d+) KiB is refused with 413", README)
    assert m and int(m.group(1)) * 1024 == api.MAX_BODY_BYTES
