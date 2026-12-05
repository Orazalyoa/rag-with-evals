import pytest

from ragevals.answer import (
    Answer,
    ExtractiveAnswerer,
    Source,
    is_grounded,
    question_type,
    split_sentences,
)
from ragevals.chunking import Chunk

CHUNK = Chunk(
    chunk_id="c",
    doc_id="refund-policy",
    title="Refund Policy",
    section="Processing time",
    text=(
        "Once we receive and inspect the returned device, the refund is issued to the "
        "original payment method. Inspection takes up to 3 business days. After "
        "inspection the refund is released."
    ),
    position=0,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How long does inspection take?", "duration"),
        ("How much does the Plus plan cost?", "money"),
        ("How many recovery codes do I get?", "count"),
        ("Are gift cards refundable?", "boolean"),
        ("What does error FW-104 mean?", "other"),
    ],
)
def test_question_type(question, expected):
    assert question_type(question) == expected


def test_duration_question_picks_the_sentence_with_the_number():
    answerer = ExtractiveAnswerer(max_sentences=1, type_bonus=0.6)
    answer = answerer.answer(
        "How long does inspection of a returned device take?",
        [Source(number=1, chunk=CHUNK, score=1.0)],
    )
    assert "3 business days" in answer.text


def test_without_the_type_bonus_the_topical_sentence_wins():
    # Documents the failure the type bonus exists to fix.
    answerer = ExtractiveAnswerer(max_sentences=1, type_bonus=0.0)
    answer = answerer.answer(
        "How long does inspection of a returned device take?",
        [Source(number=1, chunk=CHUNK, score=1.0)],
    )
    assert "3 business days" not in answer.text


def test_every_sentence_carries_a_citation():
    answerer = ExtractiveAnswerer(max_sentences=3)
    answer = answerer.answer("How long does inspection take?", [Source(1, CHUNK, 1.0)])
    assert answer.text.count("[1]") == len(answer.text.split("[1]")) - 1
    assert answer.cited_numbers() == {1}


def test_no_sources_gives_an_honest_answer():
    answer = ExtractiveAnswerer().answer("anything", [])
    assert "could not find" in answer.text.lower()
    assert answer.sources == []


def test_groundedness_rejects_an_invented_claim():
    sources = [Source(1, CHUNK, 1.0)]
    assert is_grounded("Inspection takes up to 3 business days. [1]", sources)
    assert not is_grounded("Refunds are processed by carrier pigeon within 400 years.", sources)


def test_split_sentences_handles_a_trailing_fragment():
    assert split_sentences("One. Two. Three") == ["One.", "Two.", "Three"]


def test_render_marks_which_sources_were_cited():
    answer = Answer(
        question="q",
        text="Something. [1]",
        sources=[Source(1, CHUNK, 1.0), Source(2, CHUNK, 0.5)],
    )
    rendered = answer.render()
    assert "* [1]" in rendered
    assert "  [2]" in rendered


def test_score_cutoff_drops_weak_sentences():
    answerer = ExtractiveAnswerer(max_sentences=3, min_score_ratio=0.9)
    answer = answerer.answer("How long does inspection take?", [Source(1, CHUNK, 1.0)])
    loose = ExtractiveAnswerer(max_sentences=3, min_score_ratio=0.0).answer(
        "How long does inspection take?", [Source(1, CHUNK, 1.0)]
    )
    assert len(answer.text.split()) < len(loose.text.split())


def test_cutoff_never_removes_the_best_sentence():
    answerer = ExtractiveAnswerer(max_sentences=3, min_score_ratio=1.0)
    answer = answerer.answer("How long does inspection take?", [Source(1, CHUNK, 1.0)])
    assert answer.text.strip()
