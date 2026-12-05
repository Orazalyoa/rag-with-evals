"""Tests for the command line surface.

These are slow-ish because each command builds its own pipeline, but the CLI
is what a reader of the README actually runs, so it is worth covering.
"""

import json

import pytest

from ragevals.cli import main


def test_chunks_reports_the_corpus(capsys):
    assert main(["chunks"]) == 0
    out = capsys.readouterr().out
    assert "documents" in out
    assert "tokens per chunk" in out


def test_search_prints_ranked_citations(capsys):
    assert main(["search", "how long is the warranty", "--top-k", "3"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("1.")]
    assert lines and "#" in lines[0]


def test_ask_prints_an_answer_with_sources(capsys):
    assert main(["ask", "How long is the warranty on a device?"]) == 0
    out = capsys.readouterr().out
    assert "Sources:" in out
    assert "grounded:" in out


def test_ask_output_is_ascii_encodable(capsys):
    """Guards a real failure: the Windows console cannot print an em dash."""
    main(["ask", "How long is the warranty on a device?"])
    capsys.readouterr().out.encode("cp1252")


def test_eval_emits_valid_json(capsys):
    assert main(["eval"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_questions"] > 0
    assert "recall" in payload and "5" in payload["recall"]


def test_eval_gate_passes_at_the_published_level(capsys):
    assert main(["eval", "--min-recall5", "0.80"]) == 0
    assert "OK: recall@5" in capsys.readouterr().out


def test_eval_gate_fails_when_set_impossibly_high(capsys):
    assert main(["eval", "--min-recall5", "0.999"]) == 1
    assert "FAIL" in capsys.readouterr().err


def test_ablation_writes_both_reports(tmp_path, capsys):
    assert main(["ablation", "--out", str(tmp_path)]) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert any(key.startswith("answer::") for key in metrics)
    report = (tmp_path / "metrics.md").read_text(encoding="utf-8")
    assert "Retrieval ablation" in report
    assert "Answer stage ablation" in report


def test_retriever_flag_changes_the_configuration(capsys):
    main(["eval", "--retriever", "bm25"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["retriever"] == "bm25"


def test_unknown_command_exits_with_usage():
    with pytest.raises(SystemExit):
        main(["nonsense"])
