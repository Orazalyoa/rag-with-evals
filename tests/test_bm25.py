from ragevals.bm25 import BM25, tokenize


def test_tokenizer_keeps_codes_and_decimals():
    assert "fw-104" in tokenize("Error FW-104 occurred")
    assert "99.95" in tokenize("uptime of 99.95% is promised")


def test_rare_term_outranks_a_common_one():
    corpus = [
        "the refund policy explains refunds",
        "the shipping policy explains delivery",
        "the warranty policy explains repairs",
    ]
    bm25 = BM25(corpus)
    assert bm25.search("warranty", k=1)[0].chunk_index == 2


def test_a_term_in_every_document_barely_discriminates():
    corpus = ["policy alpha", "policy beta", "policy gamma"]
    scores = BM25(corpus).scores("policy")
    assert max(scores) - min(scores) < 1e-6


def test_unknown_terms_score_zero():
    assert BM25(["alpha beta"]).scores("zeta") == [0.0]


def test_scores_one_per_document():
    corpus = ["a b", "c d", "e f"]
    assert len(BM25(corpus).scores("a")) == len(corpus)
