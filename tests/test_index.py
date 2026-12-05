import numpy as np
import pytest

from ragevals.embeddings import l2_normalise
from ragevals.index import VectorIndex


@pytest.fixture
def index() -> VectorIndex:
    vectors = l2_normalise(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32))
    return VectorIndex(vectors)


def test_finds_the_exact_match_first(index):
    hits = index.search(np.array([1.0, 0.0], dtype=np.float32), k=3)
    assert hits[0].chunk_index == 0


def test_results_are_sorted_by_descending_score(index):
    scores = [hit.score for hit in index.search(np.array([1.0, 0.2], dtype=np.float32), k=3)]
    assert scores == sorted(scores, reverse=True)


def test_k_is_clamped_to_the_index_size(index):
    assert len(index.search(np.array([1.0, 0.0], dtype=np.float32), k=99)) == 3


def test_dimension_mismatch_is_rejected(index):
    with pytest.raises(ValueError):
        index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), k=1)


def test_normalisation_leaves_zero_vectors_alone():
    out = l2_normalise(np.array([[0.0, 0.0]], dtype=np.float32))
    assert not np.isnan(out).any()
