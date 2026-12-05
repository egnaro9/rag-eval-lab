"""The extractive answerer must abstain when retrieval found nothing real.

Cosine similarity ranks every chunk, so a top-k always exists, even for a query that shares no
content word with the corpus. Returning that top chunk as "the answer", with a citation, is a
confident wrong answer, and the harness then scores it as perfectly faithful because the answer
IS its context. A hit counts only when it shares at least one content word with the query.
"""
from ragevallab.data import EVAL_SET, SAMPLE_DOCS
from ragevallab.pipeline import RagPipeline

ABSTAIN_TEXT = "I don't have information to answer that."

PIPE = RagPipeline().ingest(SAMPLE_DOCS)


def test_off_topic_query_abstains_without_a_citation():
    ans = PIPE.answer("Who won the 1998 World Cup?", k=2)
    assert ans.text == ABSTAIN_TEXT
    assert ans.citations == []
    assert ans.retrieved == [] and ans.contexts == []


def test_whitespace_and_punctuation_only_queries_abstain():
    for q in ("   ", "", "?!", "\t\n"):
        ans = PIPE.answer(q, k=2)
        assert ans.text == ABSTAIN_TEXT, repr(q)
        assert ans.citations == []


def test_stopword_only_overlap_is_not_a_match():
    # "the" and "is" appear in every chunk; that is not evidence of anything.
    ans = PIPE.answer("what is the", k=3)
    assert ans.text == ABSTAIN_TEXT


def test_answer_when_nothing_ingested_takes_the_real_empty_branch():
    # The old test ingested the corpus and passed k=0, so it never reached an empty store.
    # An un-ingested pipeline used to raise RuntimeError from the unfitted embedder.
    ans = RagPipeline().answer("Which planet is the hottest?", k=4)
    assert ans.text == ABSTAIN_TEXT
    assert ans.citations == [] and ans.retrieved == []


def test_every_eval_question_still_gets_a_cited_answer():
    # The abstain rule must not swallow real matches.
    for item in EVAL_SET:
        ans = PIPE.answer(item["q"], k=4)
        assert ans.text != ABSTAIN_TEXT, item["q"]
        assert ans.citations and len(ans.retrieved) == 4
