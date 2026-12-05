import math

from ragevals.evaluate import (
    ndcg_at_k,
    normalise,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_is_one_when_a_hit_is_inside_k():
    assert recall_at_k([False, False, True], 3) == 1.0
    assert recall_at_k([False, False, True], 2) == 0.0


def test_reciprocal_rank_uses_the_first_hit():
    assert reciprocal_rank([False, True, True]) == 0.5
    assert reciprocal_rank([False] * 10) == 0.0


def test_ndcg_is_one_for_a_perfect_ranking():
    assert ndcg_at_k([True, False, False], total_relevant=1) == 1.0


def test_ndcg_never_exceeds_one_with_several_relevant_chunks():
    # The regression this guards: a gold section split into two chunks used to
    # score above 1.0 because the ideal ranking assumed a single relevant item.
    assert ndcg_at_k([True, True, False], total_relevant=2) <= 1.0 + 1e-9


def test_ndcg_prefers_relevant_items_higher_up():
    early = ndcg_at_k([True, False, False], total_relevant=1)
    late = ndcg_at_k([False, False, True], total_relevant=1)
    assert early > late


def test_ndcg_of_an_empty_ranking_is_zero():
    assert ndcg_at_k([False, False], total_relevant=1) == 0.0
    assert ndcg_at_k([True], total_relevant=0) == 0.0


def test_discount_matches_the_definition():
    assert math.isclose(ndcg_at_k([False, True], total_relevant=1), 1 / math.log2(3))


def test_percentile_picks_a_real_observation():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile([], 0.5) == 0.0


def test_normalise_collapses_wrapped_lines():
    assert normalise("end of the\n  current period") == "end of the current period"
