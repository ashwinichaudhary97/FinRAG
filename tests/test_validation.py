import pytest

from src import validation


@pytest.fixture
def dataset(monkeypatch):
    monkeypatch.setattr(
        validation,
        "count_tokens",
        lambda text: len(text.split()),
    )

    sources = [
        {
            "source_id": "acc:e1",
            "kind": "text",
            "content": "Business disclosure",
        },
        {
            "source_id": "acc:e2",
            "kind": "table",
            "content": "| Revenue | 100 |",
        },
        {
            "source_id": "acc:e3",
            "kind": "image",
            "content": "",
        },
    ]

    records = [
        {
            "chunk_id": "acc_00000",
            "accession_number": "acc",
            "content": "Business disclosure",
            "embedding_text": "Business disclosure",
            "actual_tokens": 2,
            "source_ids": ["acc:e1", "acc:e2"],
        }
    ]

    return records, sources


def test_complete_coverage(dataset):
    records, sources = dataset

    result = validation.validate_filing(records, sources)

    assert result["source_coverage_pct"] == 100
    assert result["excluded_source_count"] == 1
    assert result["uncovered_source_count"] == 0


def test_incomplete_coverage(dataset):
    records, sources = dataset

    records[0]["source_ids"] = ["acc:e1"]

    result = validation.validate_filing(records, sources)

    assert result["source_provenance_pct"] == 100
    assert result["source_coverage_pct"] == 50
    assert result["uncovered_source_ids"] == ["acc:e2"]


def test_unresolved_provenance(dataset):
    records, sources = dataset

    records[0]["source_ids"] = ["acc:unknown"]

    with pytest.raises(ValueError, match="Unresolved"):
        validation.validate_filing(records, sources)


def test_token_count_mismatch(dataset):
    records, sources = dataset

    records[0]["actual_tokens"] = 10

    with pytest.raises(ValueError, match="token count mismatch"):
        validation.validate_filing(records, sources)


def test_token_limit(dataset):
    records, sources = dataset

    records[0]["embedding_text"] = "word " * 513
    records[0]["actual_tokens"] = 513

    with pytest.raises(ValueError, match="Token limit exceeded"):
        validation.validate_filing(records, sources)


def test_duplicate_sources(dataset):
    records, sources = dataset

    sources.append(sources[0].copy())

    with pytest.raises(ValueError, match="Duplicate source"):
        validation.validate_filing(records, sources)
