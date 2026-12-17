import pytest

from src.retrieval_metrics import (
    evaluate,
    evaluate_evidence,
    percentile,
)


def test_perfect_evidence_coverage():
    metrics = evaluate_evidence(
        ["c1", "c2"],
        {"g1", "g2"},
        {"c1": {"g1"}, "c2": {"g2"}},
    )

    assert metrics["evidence_coverage_at_5"] == 1.0
    assert metrics["complete_evidence_at_5"] == 1.0


def test_partial_evidence_coverage():
    metrics = evaluate_evidence(
        ["c1"],
        {"g1", "g2", "g3"},
        {"c1": {"g1", "g2"}},
    )

    assert metrics["evidence_coverage_at_5"] == pytest.approx(2 / 3)
    assert metrics["complete_evidence_at_5"] == 0.0


def test_alternative_evidence_not_double_counted():
    metrics = evaluate_evidence(
        ["c1", "c2"],
        {"g1", "g2"},
        {"c1": {"g1"}, "c2": {"g1"}},
    )

    assert metrics["evidence_coverage_at_5"] == 0.5


def test_evidence_at_different_cutoffs():
    chunks = [f"c{i}" for i in range(1, 21)]

    metrics = evaluate_evidence(
        chunks,
        {"g1", "g2", "g3"},
        {
            "c3": {"g1"},
            "c8": {"g2"},
            "c15": {"g3"},
        },
    )

    assert metrics["evidence_coverage_at_5"] == pytest.approx(1 / 3)
    assert metrics["evidence_coverage_at_10"] == pytest.approx(2 / 3)
    assert metrics["evidence_coverage_at_20"] == 1.0
    assert metrics["complete_evidence_at_10"] == 0.0
    assert metrics["complete_evidence_at_20"] == 1.0


def test_unmapped_evidence_remains_in_denominator():
    metrics = evaluate_evidence(
        ["c1"],
        {"g1", "g2"},
        {"c1": {"g1"}},
    )

    assert metrics["evidence_coverage_at_20"] == 0.5
    assert metrics["complete_evidence_at_20"] == 0.0


def test_empty_retrieval():
    metrics = evaluate_evidence([], {"g1"}, {})

    assert all(value == 0.0 for value in metrics.values())


def test_standard_retrieval_metrics():
    metrics = evaluate(
        ["unknown", "c1", "c2", "irrelevant", "other"],
        {"c1": 2, "c2": 1, "irrelevant": 0},
    )

    assert metrics["recall_at_5"] == 1.0
    assert metrics["precision_at_5"] == 0.4
    assert metrics["hit_rate_at_5"] == 1.0
    assert metrics["judged_at_5"] == 0.6
    assert metrics["mrr_at_10"] == 0.5
    assert 0 < metrics["ndcg_at_10"] < 1


def test_perfect_ranking():
    metrics = evaluate(
        ["c1", "c2"],
        {"c1": 2, "c2": 1},
    )

    assert metrics["mrr_at_10"] == 1.0
    assert metrics["ndcg_at_10"] == 1.0


def test_no_known_relevant_chunks():
    metrics = evaluate(["unknown"], {})

    assert metrics["recall_at_5"] is None
    assert metrics["ndcg_at_10"] is None
    assert metrics["judged_at_5"] == 0.0


def test_duplicate_retrieved_chunks():
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(["c1", "c1"], {"c1": 2})


def test_empty_required_groups():
    with pytest.raises(ValueError):
        evaluate_evidence([], set(), {})


def test_latency_percentile():
    assert percentile([10, 20, 30, 40, 50], 0.95) == pytest.approx(48)
    assert percentile([25], 0.95) == 25
