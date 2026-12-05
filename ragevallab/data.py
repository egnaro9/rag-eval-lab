"""A tiny, unambiguous demo corpus + eval set.

Each document is short enough to become a single chunk (``<doc_id>#0``), which
keeps the gold labels obvious. The corpus is deliberately factual so retrieval
either clearly works or clearly does not.
"""
from __future__ import annotations

from typing import Dict, List

SAMPLE_DOCS: Dict[str, str] = {
    "mercury": (
        "Mercury is the smallest planet in the Solar System and the closest to the Sun. "
        "It has almost no atmosphere and a heavily cratered surface."
    ),
    "venus": (
        "Venus is the second planet from the Sun and the hottest planet in the Solar System. "
        "Its thick carbon dioxide atmosphere traps heat in a runaway greenhouse effect."
    ),
    "earth": (
        "Earth is the third planet from the Sun and the only known planet to support life. "
        "About seventy one percent of its surface is covered by water."
    ),
    "mars": (
        "Mars is the fourth planet from the Sun and is called the Red Planet because of iron oxide. "
        "It hosts Olympus Mons, the tallest volcano in the Solar System."
    ),
    "jupiter": (
        "Jupiter is the largest planet in the Solar System and is a gas giant of hydrogen and helium. "
        "Its Great Red Spot is a storm larger than Earth."
    ),
    "saturn": (
        "Saturn is the sixth planet from the Sun and is famous for its ring system of ice and rock. "
        "It is the second largest planet in the Solar System."
    ),
}

# Gold chunk ids are ``<doc_id>#0`` because each doc fits in one chunk.
EVAL_SET: List[dict] = [
    {"q": "Which planet is the hottest in the Solar System?", "gold_ids": ["venus#0"]},
    {"q": "What is the tallest volcano in the Solar System?", "gold_ids": ["mars#0"]},
    {"q": "Which planet is famous for its ring system?", "gold_ids": ["saturn#0"]},
    # A wrong answer the harness cannot see, kept in the suite and labelled so the run says
    # so itself. TF-IDF ranks Saturn's "second largest planet" above Jupiter, the extractive
    # answer is copied from that chunk, so it is perfectly "faithful" to its context and
    # correct about nothing. recall@k still finds jupiter#0 in the top 4. Faithfulness checks
    # grounding, not truth; tests/test_claims.py fails if retrieval ever gets this right, so
    # the label cannot outlive the bug.
    {"q": "What is the largest planet?", "gold_ids": ["jupiter#0"],
     "note": "KNOWN WRONG: the top chunk is Saturn's (\"second largest\"), not the gold "
             "Jupiter chunk. Faithful to its context, so not flagged; grounding is not truth."},
    {"q": "Which planet is closest to the Sun?", "gold_ids": ["mercury#0"]},
]

# A deliberately wrong answer used to prove the eval harness flags an answer whose
# content words are missing from its context. Three of its six content words
# (neptune, volcanic, geysers) appear in none of the four retrieved chunks, so
# faithfulness is 3/6 = 0.5, under the 0.6 threshold, and the case is flagged.
PLANTED = {
    "q": "Which planet is the hottest in the Solar System?",
    "gold_ids": ["venus#0"],
    "hallucinated_answer": "Neptune is the hottest planet because of its volcanic geysers.",
    "note": "PLANTED hallucination: half its content words are not in the retrieved context.",
}
