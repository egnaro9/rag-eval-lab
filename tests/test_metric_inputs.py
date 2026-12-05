"""k must be a positive integer, and a repeated id is one retrieval, not several.

A negative k sliced from the end of the list and reported precision 1.0; ['a','a','a'] gave an
nDCG of 2.13. Both are plausible-looking wrong numbers, so they raise or are collapsed instead.
"""
import math

import pytest

from ragevallab.evals import ndcg_at_k, precision_at_k, recall_at_k

METRICS = (precision_at_k, recall_at_k, ndcg_at_k)


@pytest.mark.parametrize("fn", METRICS)
@pytest.mark.parametrize("k", [0, -1, -3, True, False, 2.0, 1.5, math.nan, math.inf, "3", None])
def test_invalid_k_raises(fn, k):
    with pytest.raises((ValueError, TypeError)):
        fn(["a", "x"], ["a"], k)


def test_duplicate_retrieved_ids_count_once():
    assert ndcg_at_k(["a", "a", "a"], ["a"], 10) == 1.0
    assert precision_at_k(["a", "a", "b"], ["a"], 3) == 0.5      # two distinct ids, one hit
    assert recall_at_k(["a", "a"], ["a", "b"], 2) == 0.5
    # A duplicate must not push a later hit out of the top k.
    assert recall_at_k(["x", "x", "a"], ["a"], 2) == 1.0


def test_ndcg_is_bounded_by_one():
    assert ndcg_at_k(["a", "b", "a", "b"], ["a", "b"], 4) <= 1.0
