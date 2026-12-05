"""An answer needs evidence that is about the question, not one shared common word.

Every chunk in the demo corpus says "planet", most say "Sun", "Solar" and "System". A question
that shares only such a word with a chunk ("Is Pluto a planet?") has nothing in the corpus to
answer it with, and returning the top chunk with a citation is a confident wrong answer that the
faithfulness check then scores as perfect (the answer IS its context).
"""
import pytest

from ragevallab.data import EVAL_SET, SAMPLE_DOCS
from ragevallab.pipeline import RagPipeline

ABSTAIN_TEXT = "I don't have information to answer that."
PIPE = RagPipeline().ingest(SAMPLE_DOCS)

OFF_TOPIC = [
    "Is Pluto a planet?",
    "Who discovered the Sun?",
    "Is water wet?",
    "Which planet has the most moons?",
    "Москва planet",
    "Tell me about the Solar System",
    "planet sun solar system",
    "Is the Sun a star?",
    "How far is Earth from the Sun?",
    "What color is the sky on Earth?",
]


@pytest.mark.parametrize("q", OFF_TOPIC)
def test_off_topic_questions_abstain(q):
    ans = PIPE.answer(q, k=4)
    assert ans.text == ABSTAIN_TEXT, (q, ans.citations)
    assert ans.citations == [] and ans.retrieved == [] and ans.contexts == []


# On-topic controls, each with the chunk it must cite. Paraphrases, not only the eval set,
# so the gate is not tuned to five strings.
ON_TOPIC = [
    ("What is the hottest planet?", "venus#0"),
    ("Which planet has a thick carbon dioxide atmosphere?", "venus#0"),
    ("Where is Olympus Mons?", "mars#0"),
    ("Which planet is called the Red Planet?", "mars#0"),
    ("Which planet has the Great Red Spot?", "jupiter#0"),
    ("Which planet has a ring system of ice and rock?", "saturn#0"),
    ("Which planet is known to support life?", "earth#0"),
    ("Which planet has a heavily cratered surface?", "mercury#0"),
    ("What is the gas giant made of hydrogen and helium?", "jupiter#0"),
]


@pytest.mark.parametrize("q,cite", ON_TOPIC)
def test_on_topic_questions_are_answered_and_cited(q, cite):
    ans = PIPE.answer(q, k=4)
    assert ans.text != ABSTAIN_TEXT, q
    assert ans.citations == [cite], (q, ans.citations)


def test_answered_questions_keep_the_full_top_k():
    # The gate decides whether to answer; it does not shorten the ranking the metrics score.
    for item in EVAL_SET:
        ans = PIPE.answer(item["q"], k=4)
        assert len(ans.retrieved) == 4 and len(ans.contexts) == 4, item["q"]


def test_relevance_is_exposed_and_separates_the_two_sets():
    """The threshold sits between the best off-topic score and the worst on-topic score."""
    from ragevallab.pipeline import MIN_RELEVANCE
    off = max(PIPE.relevance(q, r) for q in OFF_TOPIC for r in PIPE.retrieve(q, k=4))
    on = min(max(PIPE.relevance(q, r) for r in PIPE.retrieve(q, k=4)) for q, _ in ON_TOPIC)
    assert off < MIN_RELEVANCE <= on, (off, MIN_RELEVANCE, on)
    # pipeline.py's comment quotes these two margins
    assert (round(off, 2), round(on, 2)) == (0.43, 0.75)


def test_the_readme_stemming_example_is_true():
    # README: "Which planet supports life?" abstains because the corpus says "support".
    assert PIPE.answer("Which planet supports life?").text == ABSTAIN_TEXT
