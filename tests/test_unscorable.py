"""gradecore 0.10.3 tokenizes with [a-z0-9]+, so a word in any other script is invisible to it.

'Venus 是 太阳系 中 最冷 的 行星' ("Venus is the coldest planet in the solar system") scores 1.0
because only "venus" is seen. Until gradecore can read those words, the harness must not report
such an answer as grounded: it flags it as unscorable instead.
"""
from ragevallab.cli import compute_eval_run
from ragevallab.data import SAMPLE_DOCS
from ragevallab.evals import evaluate, grade_answer
from ragevallab.pipeline import Answer, RagPipeline

PIPE = RagPipeline().ingest(SAMPLE_DOCS)
Q = "Which planet is the hottest in the Solar System?"
CTX = PIPE.answer(Q, k=4).contexts

FOREIGN = [
    "Venus 是 太阳系 中 最冷 的 行星",
    "Vénus est la planète la plus froide du système solaire",
    "Venus is the coldest planet, Сатурн",
    "Venus is the hottest planet in the Solar System. 不是",
]


def test_non_ascii_answers_are_flagged_as_unscorable():
    for a in FOREIGN:
        g = grade_answer(a, CTX)
        assert g["flagged"] is True, a
        assert g["unscorable"], a


def test_plain_ascii_answers_are_graded_as_before():
    g = grade_answer("Venus is the hottest planet in the Solar System.", CTX)
    assert g["flagged"] is False and g["unscorable"] == [] and g["faithfulness"] == 1.0
    g = grade_answer("Neptune is the hottest planet because of its volcanic geysers.", CTX)
    assert g["flagged"] is True and g["unscorable"] == [] and g["faithfulness"] == 0.5


def test_symbols_and_emoji_are_not_words():
    g = grade_answer("Venus is the hottest planet in the Solar System. 🔥 465 °C", CTX)
    assert g["unscorable"] == []


def test_evaluate_flags_and_notes_an_unscorable_case():
    fake = Answer(query=Q, text=FOREIGN[0], citations=["venus#0"],
                  retrieved=PIPE.answer(Q, k=4).retrieved, contexts=CTX)
    run = evaluate([{"q": Q, "gold_ids": ["venus#0"]}], lambda q: fake, k=4)
    case = run.cases[0]
    assert case.flagged is True
    assert "UNSCORABLE" in case.note
    assert run.metrics["flagged_cases"] == 1.0


def test_the_demo_eval_run_is_unchanged():
    run = compute_eval_run(4)
    assert [c.flagged for c in run.cases] == [False, False, False, False, False, True]
