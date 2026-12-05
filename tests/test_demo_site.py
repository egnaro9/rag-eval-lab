"""The browser demo and the workflows that build, test and publish it.

The page itself only runs in a browser, so CI runs scripts/demo_smoke.py against the built site in
headless Chromium. These tests pin the parts that can be read: the CSS that keeps long words
inside a 320px screen, what the page says about itself, and that the site Pages publishes is the
one CI built and tested rather than a rebuild.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
HTML = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
APP = (ROOT / "demo" / "app.js").read_text(encoding="utf-8")
WF = ROOT / ".github" / "workflows"


def _css_rule(selector: str) -> str:
    m = re.search(r"(?m)^\s*" + re.escape(selector) + r"\{([^}]*)\}", HTML)
    assert m, selector
    return m.group(1).replace(" ", "")


def test_scored_tokens_wrap_instead_of_widening_the_page():
    rule = _css_rule(".tok")
    assert "overflow-wrap:anywhere" in rule and "max-width:100%" in rule


def test_the_page_does_not_describe_itself_wrongly():
    assert "stdlib-only, which is exactly why" not in HTML      # it depends on gradecore
    assert "Written by the deploy workflow" not in HTML           # pages.yml writes wheel.js
    assert "gradecore @ git+" not in APP                          # METADATA pins ==0.10.3


def test_the_page_states_the_non_ascii_limit_and_uses_the_package_grader():
    assert "non-ASCII" in HTML
    assert "grade_answer" in APP


def _job(workflow: str, name: str) -> str:
    """The text of one job in a workflow file (no YAML dependency in the test extra)."""
    text = (WF / workflow).read_text(encoding="utf-8")
    m = re.search(rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text)
    assert m, f"{workflow} has no job {name}"
    return m.group(1)


def test_ci_builds_the_wheel_tests_it_installed_and_boots_the_demo():
    text = _job("ci.yml", "demo")
    assert "--require-hashes" in text and "ci/build-requirements.txt" in text
    assert "--no-isolation" in text                     # the pinned setuptools, not a fresh one
    assert "scripts/build_site.sh" in text
    assert "scripts/demo_smoke.py" in text
    assert re.search(r"playwright==\d+\.\d+\.\d+", text)
    assert "pytest" in text and "site-packages" in text   # the suite ran against the wheel
    assert "upload-artifact" in text and "demo-site" in text


def test_pages_publishes_the_tested_site_and_never_rebuilds():
    text = (WF / "pages.yml").read_text(encoding="utf-8")
    run_lines = "\n".join(l for l in text.splitlines() if not l.strip().startswith("#"))
    assert "download-artifact" in text and "demo-site" in text
    assert "github.event.workflow_run.id" in text
    assert "python -m build" not in run_lines and "pip install" not in run_lines
    assert re.search(r"(?m)^  actions: read$", text)


def test_build_requirements_are_hash_pinned():
    text = (ROOT / "ci" / "build-requirements.txt").read_text(encoding="utf-8")
    body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    entries = [e for e in re.split(r"\n(?=[A-Za-z0-9])", body) if e.strip()]
    assert entries, "no build requirements"
    for e in entries:
        assert re.match(r"[A-Za-z0-9_.-]+==[0-9]", e), e
        assert re.search(r"--hash=sha256:[0-9a-f]{64}", e), e
