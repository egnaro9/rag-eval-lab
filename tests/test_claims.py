"""Claims in the README, the demo and the build files, checked against the code.

Every sentence here was once true or never was. Each test reads the claim from the file that
makes it, so the claim and the check cannot drift apart without this going red.
"""
from __future__ import annotations

import pathlib
import re
import tomllib

import pytest

from ragevallab.data import EVAL_SET, SAMPLE_DOCS
from ragevallab.evals import FAITHFULNESS_THRESHOLD, faithfulness, grade_answer
from ragevallab.pipeline import RagPipeline

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
WF = ROOT / ".github" / "workflows"


def _block(text: str, name: str) -> str:
    m = re.search(rf"<!-- {name}:start -->(.*?)<!-- {name}:end -->", text, re.S)
    assert m, f"README is missing the {name} block"
    return m.group(1)


def _rows(block: str):
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or set(cells[0]) <= set("-: ") or cells[0].lower() == "answer":
            continue
        yield cells


# ───────────── what faithfulness catches, and what it does not ─────────────

def test_readme_faithfulness_examples_are_what_the_check_actually_returns():
    """README lists answers to the hottest-planet question with their scores, including the
    ones the lexical check MISSES. Recompute each against the real top-4 retrieval."""
    pipe = RagPipeline().ingest(SAMPLE_DOCS)
    ctx = pipe.answer("Which planet is the hottest in the Solar System?", k=4).contexts
    rows = list(_rows(_block(README, "faithfulness-examples")))
    assert len(rows) >= 5
    kinds = set()
    for answer_cell, score_cell, flag_cell, *_ in rows:
        answer = answer_cell.strip("`\" ")
        got = faithfulness(answer, ctx)
        assert f"{got:.2f}" == score_cell, f"{answer!r}: README says {score_cell}, got {got:.2f}"
        flagged = grade_answer(answer, ctx)["flagged"]      # the harness's own flag
        assert flag_cell.lower().startswith("yes" if flagged else "no"), answer
        kinds.add(flagged)
    assert kinds == {True, False}, "the table must show both a catch and a miss"


def test_no_copy_promises_that_any_false_answer_gets_flagged():
    demo = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    for text, where in ((README, "README.md"), (demo, "demo/index.html")):
        flat = re.sub(r"\s+", " ", text)
        assert "names entities absent from its own retrieved context scores low and gets" not in flat, where
        assert "Make something up and watch it get caught" not in flat, where
        assert "false</strong> answer scores low and gets flagged" not in flat, where


# ───────────── the largest-planet case is a wrong answer, and says so ─────────────

def test_the_largest_planet_case_is_labelled_as_a_known_wrong_answer():
    item = next(i for i in EVAL_SET if i["q"] == "What is the largest planet?")
    pipe = RagPipeline().ingest(SAMPLE_DOCS)
    top = pipe.answer(item["q"], k=4).citations[0]
    # If retrieval is ever fixed, this fails and the note must go: the label has to stay true.
    assert top == "saturn#0" and top not in item["gold_ids"]
    assert "KNOWN WRONG" in item.get("note", "")


# ───────────── dependency statements ─────────────

def _gradecore_pin() -> str:
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    (pin,) = [d for d in deps if d.startswith("gradecore")]
    assert pin.startswith("gradecore==")
    return pin.split("==", 1)[1]


def test_requirements_txt_carries_the_same_gradecore_pin():
    req = (ROOT / "requirements.txt").read_text()
    assert f"gradecore=={_gradecore_pin()}" in req
    assert "ZERO runtime dependencies" not in req


def test_dockerfile_does_not_install_git_for_a_dependency_that_is_on_pypi():
    df = (ROOT / "Dockerfile").read_text()
    assert "git" not in re.sub(r"#.*", "", df)


def test_worker_pins_the_same_gradecore():
    w = (ROOT / "worker" / "pyproject.toml").read_text()
    assert f'"gradecore=={_gradecore_pin()}"' in w


# ───────────── the browser demo runs the pinned gradecore, after CI ─────────────

def test_the_demo_ships_the_pinned_gradecore_not_a_moving_branch():
    ci, pages = (WF / "ci.yml").read_text(), (WF / "pages.yml").read_text()
    site = (ROOT / "scripts" / "build_site.sh").read_text()
    for text in (ci, pages):
        assert "repository: egnaro9/gradecore" not in text, "a checkout of gradecore tracks main"
    assert f"gradecore=={_gradecore_pin()}" in ci
    gc_sha = "9ab5634e74dda8213a0c2ba49afc9821f180c145eddcfc581f7345769233ff7c"
    for text in (ci, pages, site):                 # fetched, assembled and published: checked
        assert gc_sha in text


def test_pages_publishes_only_after_ci_succeeded():
    pages = (WF / "pages.yml").read_text()
    assert "workflow_run:" in pages and re.search(r"workflows:\s*\[\s*ci\s*\]", pages)
    assert "conclusion == 'success'" in pages
    assert not re.search(r"^\s*push:", pages, re.M), "a push trigger publishes before CI finishes"


def test_demo_refuses_a_gradecore_that_is_not_the_pin():
    app = (ROOT / "demo" / "app.js").read_text()
    assert "gradecore-0.1.0" not in app
    assert "PINNED_GRADECORE" in app


# ───────────── supply chain and CI gates ─────────────

def _workflows():
    return {p.name: p.read_text() for p in sorted(WF.glob("*.yml"))}


def test_every_action_is_pinned_to_a_full_commit_sha():
    for name, text in _workflows().items():
        for ref in re.findall(r"uses:\s*([^\s#]+)", text):
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref), f"{name}: {ref}"


def test_no_git_dependency_tracks_a_branch():
    for name, text in _workflows().items():
        for url in re.findall(r"git\+https://[^\s'\"]+", text):
            assert re.search(r"@[0-9a-f]{40}$", url), f"{name}: {url} is a moving ref"


def test_every_workflow_declares_permissions():
    for name, text in _workflows().items():
        assert re.search(r"^permissions:", text, re.M), name


def test_scifact_download_is_checksummed():
    ci = (WF / "ci.yml").read_text()
    assert re.search(r"[0-9a-f]{64}\s+scifact\.zip", ci)
    assert "curl -fsSL" in ci


def test_archive_freshness_can_fail_a_workflow():
    """It lived in a continue-on-error job, so it could only ever annotate a green run."""
    fresh = WF / "freshness.yml"
    assert fresh.exists()
    text = fresh.read_text()
    assert "check_archive_freshness.py" in text
    assert "continue-on-error" not in text
    assert "check_archive_freshness.py" not in (WF / "ci.yml").read_text()


# ───────────── local compose and image hygiene ─────────────

def test_compose_publishes_postgres_on_loopback_only():
    compose = (ROOT / "docker-compose.yml").read_text()
    assert '"127.0.0.1:5432:5432"' in compose
    assert re.search(r"\n  eval:\n(?:(?!\n  \w).)*depends_on", compose, re.S) is None


def test_dockerignore_keeps_local_secrets_out_of_the_image():
    ign = (ROOT / ".dockerignore").read_text().split()
    for must in (".env", ".venv", ".git", "scifact"):
        assert must in ign


def test_demo_page_scores_are_what_the_check_returns():
    """The demo's Part 2 intro quotes two misses with their scores; recompute them."""
    demo = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    quoted = re.findall(r'&quot;|"([^"<>]{10,}?)" \((\d\.\d+)', demo)
    quoted = [q for q in quoted if isinstance(q, tuple) and q[0]]
    assert len(quoted) >= 2, quoted
    pipe = RagPipeline().ingest(SAMPLE_DOCS)
    ctx = pipe.answer("Which planet is the hottest in the Solar System?", k=4).contexts
    for answer, score in quoted:
        got = faithfulness(answer, ctx)
        assert abs(got - float(score)) < 1e-9, (answer, score, got)
        assert got >= FAITHFULNESS_THRESHOLD, f"{answer!r} is quoted as a miss but is flagged"


def test_container_images_are_pinned_by_digest():
    df = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^FROM python:3\.12-slim@sha256:[0-9a-f]{64}$", df, re.M)
    for text in ((ROOT / "docker-compose.yml").read_text(), (WF / "ci.yml").read_text()):
        for img in re.findall(r"image:\s*(\S+)", text):
            assert re.search(r"@sha256:[0-9a-f]{64}$", img), img
