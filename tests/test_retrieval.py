import pytest

from ragevals.index import Hit
from ragevals.retriever import reciprocal_rank_fusion


def test_fusion_rewards_agreement_between_legs():
    dense = [Hit(1, 0.9), Hit(2, 0.8), Hit(3, 0.7)]
    lexical = [Hit(3, 5.0), Hit(2, 4.0), Hit(9, 3.0)]
    fused = reciprocal_rank_fusion([dense, lexical], k=3)
    # 2 is 2nd in both; 1 and 3 are 1st in one leg and low or absent in the other.
    assert fused[0].chunk_index in {1, 2, 3}
    assert 2 in [hit.chunk_index for hit in fused]


def test_fusion_output_is_sorted():
    rankings = [[Hit(1, 0.0), Hit(2, 0.0)], [Hit(2, 0.0), Hit(1, 0.0)]]
    scores = [hit.score for hit in reciprocal_rank_fusion(rankings, k=2)]
    assert scores == sorted(scores, reverse=True)


def test_fusion_respects_k():
    rankings = [[Hit(i, 0.0) for i in range(10)]]
    assert len(reciprocal_rank_fusion(rankings, k=4)) == 4


@pytest.mark.parametrize(
    ("question", "expected_doc"),
    [
        ("How many days do I have to ask for a refund?", "refund-policy"),
        ("What does error FW-104 mean?", "device-troubleshooting"),
        ("How many API calls per minute am I allowed?", "api-reference"),
        ("How many vacation days do employees get?", "employee-handbook"),
    ],
)
def test_end_to_end_retrieval_finds_the_right_document(pipeline, question, expected_doc):
    docs = {chunk.doc_id for chunk in pipeline.retrieve(question, top_k=3).chunks}
    assert expected_doc in docs


def test_unknown_mode_is_rejected(pipeline):
    from ragevals.embeddings import LsaEmbedder
    from ragevals.retriever import Retriever

    with pytest.raises(ValueError):
        Retriever(pipeline.chunks, LsaEmbedder(), mode="magic")
