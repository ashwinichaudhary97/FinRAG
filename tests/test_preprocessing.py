import pandas as pd
import pytest

from src import preprocessing
from src.preprocessing import resolve_parent_id


@pytest.mark.parametrize(
    ("element_id", "expected"),
    [
        ("sec2md-p31-t0-974cee90", "sec2md-p31-t0-974cee90"),
        ("table-id:part-0", "table-id"),
        ("table-id:part-12", "table-id"),
        ("table-id:part-other", "table-id:part-other"),
    ],
)
def test_parent_element_resolution(element_id, expected):
    assert resolve_parent_id(element_id) == expected


def test_complete_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(preprocessing, "DATA", tmp_path)

    pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "pilot": [1],
        }
    ).to_csv(
        tmp_path / "companies.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "ticker": ["AAPL"] * 3,
            "fiscal_year": [2023, 2024, 2025],
            "accession_number": ["a", "b", "c"],
        }
    ).to_csv(
        tmp_path / "filing_manifest.csv",
        index=False,
    )

    manifest = preprocessing.select_manifest(pilot=True)

    assert len(manifest) == 3


def test_incomplete_manifest_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(preprocessing, "DATA", tmp_path)

    pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "pilot": [1],
        }
    ).to_csv(
        tmp_path / "companies.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "ticker": ["AAPL"] * 2,
            "fiscal_year": [2023, 2024],
            "accession_number": ["a", "b"],
        }
    ).to_csv(
        tmp_path / "filing_manifest.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="Missing filings"):
        preprocessing.select_manifest(pilot=True)


def test_duplicate_manifest_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(preprocessing, "DATA", tmp_path)

    pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "pilot": [1],
        }
    ).to_csv(
        tmp_path / "companies.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "ticker": ["AAPL"] * 4,
            "fiscal_year": [2023, 2024, 2025, 2025],
            "accession_number": ["a", "b", "c", "d"],
        }
    ).to_csv(
        tmp_path / "filing_manifest.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        preprocessing.select_manifest(pilot=True)
