"""Lightweight retrieval configuration tests."""

import pytest

from src.retrieval import Retriever, SearchFilters


def test_default_connection(monkeypatch):
    for name in (
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "QDRANT_COLLECTION",
    ):
        monkeypatch.delenv(name, raising=False)

    retriever = Retriever()

    assert retriever.url == "http://127.0.0.1:6333"
    assert retriever.collection == "finrag_v1"
    assert retriever.api_key is None
    assert retriever.device == "cpu"


def test_environment_configuration(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "https://example.invalid")
    monkeypatch.setenv("QDRANT_COLLECTION", "test_collection")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")

    retriever = Retriever()

    assert retriever.url == "https://example.invalid"
    assert retriever.collection == "test_collection"
    assert retriever.api_key == "test-key"


def test_explicit_configuration(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION", "environment_collection")

    retriever = Retriever(collection="explicit_collection")

    assert retriever.collection == "explicit_collection"


def test_lazy_initialization():
    retriever = Retriever()

    for name in (
        "client",
        "dense_model",
        "sparse_model",
        "reranker",
    ):
        assert name not in retriever.__dict__


def test_filter_defaults():
    filters = SearchFilters()

    assert filters.tickers == ()
    assert filters.filing_years == ()
    assert filters.sectors == ()
    assert filters.accessions == ()


def test_filter_immutable():
    filters = SearchFilters(tickers=("AAPL",))

    with pytest.raises(AttributeError):
        filters.tickers = ("MSFT",)
