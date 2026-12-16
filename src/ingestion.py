import argparse
import os
import time
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from edgar import Company, set_identity

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST = DATA_DIR / "filing_manifest.csv"
YEARS = {2023, 2024, 2025}


def get_fiscal_year(html):
    soup = BeautifulSoup(html, "xml")
    element = soup.find(attrs={"name": "dei:DocumentFiscalYearFocus"})

    if element is None:
        raise ValueError("Fiscal year missing from inline XBRL")

    return int(element.get_text(strip=True))


def ingest(pilot=False):
    identity = os.environ.get("EDGAR_IDENTITY")

    if not identity:
        raise RuntimeError("Set EDGAR_IDENTITY before running ingestion")

    set_identity(identity)

    companies = pd.read_csv(DATA_DIR / "companies.csv")

    if pilot:
        companies = companies[companies["pilot"] == 1]

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    records = pd.read_csv(MANIFEST).to_dict("records") if MANIFEST.exists() else []

    start = time.perf_counter()

    for company in companies.itertuples(index=False):
        ticker = company.ticker

        existing_years = {
            int(row["fiscal_year"])
            for row in records
            if row["ticker"] == ticker
            and (ROOT / row["local_path"]).is_file()
            and (ROOT / row["local_path"]).stat().st_size > 0
        }

        missing_years = YEARS - existing_years

        if not missing_years:
            print(f"{ticker}: all required filings already downloaded")
            continue

        print(f"\nProcessing {ticker}: {company.company_name}")

        filings = Company(ticker).get_filings(
            form="10-K",
            amendments=False,
            filing_date="2022-01-01:2026-12-31",
        )

        for filing in filings:
            if not missing_years:
                break

            html = filing.html()

            if not html:
                raise ValueError(f"Empty HTML: {filing.accession_number}")

            year = get_fiscal_year(html)

            if year not in missing_years:
                continue

            accession = filing.accession_number
            folder = RAW_DIR / ticker
            folder.mkdir(parents=True, exist_ok=True)

            path = folder / f"{year}_{accession}.html"
            path.write_text(html, encoding="utf-8")

            record = {
                "ticker": ticker,
                "company_name": company.company_name,
                "sector": company.sector,
                "fiscal_year": year,
                "period_end": str(filing.period_of_report),
                "filing_date": str(filing.filing_date),
                "cik": filing.cik,
                "accession_number": accession,
                "filing_url": filing.filing_url,
                "local_path": path.relative_to(ROOT).as_posix(),
                "html_size_mb": round(path.stat().st_size / 1024**2, 3),
            }

            records = [row for row in records if row["accession_number"] != accession]
            records.append(record)

            pd.DataFrame(records).sort_values(["ticker", "fiscal_year"]).to_csv(
                MANIFEST, index=False
            )

            missing_years.remove(year)

            print(f"  FY{year} | {record['html_size_mb']:.3f} MiB | {accession}")

        if missing_years:
            raise RuntimeError(f"{ticker}: missing fiscal years {sorted(missing_years)}")

    elapsed = time.perf_counter() - start

    print("\n===== INGESTION SUMMARY =====")
    print(f"Companies requested: {len(companies)}")
    print(f"Filings expected: {len(companies) * len(YEARS)}")
    print(f"Total manifest records: {len(records)}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SEC 10-K filings")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    ingest(pilot=args.pilot)
