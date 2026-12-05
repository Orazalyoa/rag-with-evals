import pytest

from ragevals.chunking import Chunk, _window, load_corpus, merge_section, split_markdown

DOC = """# Title

Intro line.

## First section

alpha beta gamma delta epsilon zeta eta theta iota kappa

## Second section

one two three four five
"""


def test_h1_becomes_the_title_not_a_section():
    chunks = split_markdown(DOC, "doc", size=50, overlap=5)
    assert all(chunk.title == "Title" for chunk in chunks)
    assert "Title" not in {chunk.section for chunk in chunks}


def test_sections_are_preserved():
    chunks = split_markdown(DOC, "doc", size=50, overlap=5)
    assert {c.section for c in chunks} == {"Introduction", "First section", "Second section"}


def test_a_chunk_never_spans_two_sections():
    chunks = split_markdown(DOC, "doc", size=4, overlap=1)
    for chunk in chunks:
        assert "##" not in chunk.text


def test_windows_overlap_by_the_requested_amount():
    tokens = [str(i) for i in range(20)]
    windows = _window(tokens, size=8, overlap=3)
    assert windows[0][-3:] == windows[1][:3]


def test_window_rejects_overlap_at_or_above_size():
    with pytest.raises(ValueError):
        _window(["a", "b"], size=2, overlap=2)


def test_short_tail_is_merged_backwards():
    # 11 tokens, size 8, step 5 -> the tail would be a single token.
    windows = _window([str(i) for i in range(11)], size=8, overlap=3)
    assert all(len(w) >= 8 // 3 for w in windows)


def test_citation_is_stable():
    chunk = Chunk("id", "refund-policy", "Refund Policy", "Processing time", "text", 0)
    assert chunk.citation == "refund-policy#Processing time"


def test_merge_section_removes_the_overlap():
    first = Chunk("a", "d", "T", "S", "one two three four", 0)
    second = Chunk("b", "d", "T", "S", "three four five six", 1)
    merged = merge_section([second, first])  # order should not matter
    assert merged.text == "one two three four five six"


def test_corpus_loads_and_every_chunk_has_text(config):
    chunks = load_corpus(config.corpus_dir, config.chunk_size, config.chunk_overlap)
    assert len(chunks) > 50
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(chunk.section for chunk in chunks)


def test_missing_corpus_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path, 50, 10)
