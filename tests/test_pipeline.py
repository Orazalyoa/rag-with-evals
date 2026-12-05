import json

import pytest

from ragevals.config import RagConfig
from ragevals.evaluate import evaluate, load_qa

# The gate the CI job enforces. Set below the measured value so an unrelated
# refactor does not fail the build, but high enough to catch a real regression.
RECALL5_GATE = 0.80
ANSWER_GATE = 0.65


@pytest.fixture(scope="module")
def report(pipeline, config):
    return evaluate(pipeline, load_qa(config.qa_path, split="test"))


def test_labels_point_at_sections_that_exist(pipeline, config):
    sections = {(chunk.doc_id, chunk.section) for chunk in pipeline.chunks}
    for item in load_qa(config.qa_path, split="all"):
        assert (item.gold_doc, item.gold_section) in sections, item.qid


def test_dev_and_test_do_not_overlap(config):
    dev = {item.qid for item in load_qa(config.qa_path, split="dev")}
    test = {item.qid for item in load_qa(config.qa_path, split="test")}
    assert dev and test
    assert dev.isdisjoint(test)


def test_every_question_is_in_exactly_one_split(config):
    every = load_qa(config.qa_path, split="all")
    assert len(every) == len({item.qid for item in every})
    assert all(item.split in {"dev", "test"} for item in every)


def test_recall_does_not_regress(report):
    assert report.recall[5] >= RECALL5_GATE


def test_answer_accuracy_does_not_regress(report):
    assert report.answer_accuracy >= ANSWER_GATE


def test_recall_is_monotone_in_k(report):
    values = [report.recall[k] for k in sorted(report.recall)]
    assert values == sorted(values)


def test_answer_cites_only_real_sources(pipeline):
    answer, _ = pipeline.ask("How long is the warranty on a device?")
    assert answer.cited_numbers() <= {source.number for source in answer.sources}
    assert answer.grounded


def test_a_source_is_never_listed_twice(pipeline):
    _, _ = pipeline.ask("How long is the warranty on a device?")
    answer, _ = pipeline.ask("What is not covered by the warranty?")
    citations = [(s.chunk.doc_id, s.chunk.section) for s in answer.sources]
    assert len(citations) == len(set(citations))


def test_report_is_json_serialisable(report):
    json.dumps(report.to_dict())


def test_unknown_split_is_an_error(config):
    with pytest.raises(ValueError):
        load_qa(config.qa_path, split="nonexistent")


def test_config_round_trips_to_json():
    json.dumps(RagConfig().to_dict())
