import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
from sec2md import extract_sections, parse_filing

from src.financial_chunker import FinancialChunker
from src.token_budget import TOKEN_LIMIT, count_tokens, finalize_chunk
from src.validation import validate_filing

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

CHUNK_SIZE = 384
CHUNK_OVERLAP = 64
MAX_TABLE_TOKENS = 384

REQUIRED_SECTIONS = {
    "ITEM 1",
    "ITEM 1A",
    "ITEM 7",
    "ITEM 8",
}

YEARS = {2023, 2024, 2025}


def resolve_parent_id(element_id):
    return re.sub(r":part-\d+$", "", element_id)


def process_filing(row):
    start = time.perf_counter()

    html = (ROOT / row.local_path).read_bytes()

    pages = parse_filing(
        html,
        include_elements=True,
        embed_images=False,
    )

    if not pages:
        raise ValueError("No pages extracted")

    sections = extract_sections(
        pages,
        filing_type="10-K",
    )

    elements = {element.id: element for page in pages for element in page.elements}

    metadata = {
        "ticker": row.ticker,
        "company_name": row.company_name,
        "sector": row.sector,
        "fiscal_year": int(row.fiscal_year),
        "period_end": str(row.period_end),
        "accession_number": row.accession_number,
        "filing_url": row.filing_url,
    }

    source_records = []

    for order, element in enumerate(elements.values()):
        source_records.append(
            {
                **metadata,
                "source_id": (f"{row.accession_number}:{element.id}"),
                "element_id": element.id,
                "element_order": order,
                "kind": str(element.kind),
                "content": element.content,
                "page_start": element.page_start,
                "page_end": element.page_end,
            }
        )

    header = f"{row.company_name} ({row.ticker}) | FY{row.fiscal_year} | Form 10-K"

    chunker = FinancialChunker(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        max_table_tokens=MAX_TABLE_TOKENS,
    )

    native_chunks = chunker.split(
        pages,
        header=header,
    )

    records = []
    repaired = 0

    for native_chunk in native_chunks:
        if count_tokens(native_chunk.embedding_text) > TOKEN_LIMIT:
            repaired += 1

        for chunk in finalize_chunk(native_chunk):
            if not chunk.content.strip():
                continue

            actual_tokens = count_tokens(chunk.embedding_text)

            if actual_tokens > TOKEN_LIMIT:
                raise ValueError("Token limit exceeded")

            element_ids = list(dict.fromkeys(chunk.element_ids or []))

            if not element_ids:
                raise ValueError("Missing source provenance")

            parent_ids = list(
                dict.fromkeys(resolve_parent_id(element_id) for element_id in element_ids)
            )

            missing = set(parent_ids) - elements.keys()

            if missing:
                raise ValueError(f"Unresolved source elements: {missing}")

            start_page = min(elements[element_id].page_start for element_id in parent_ids)

            end_page = max(elements[element_id].page_end for element_id in parent_ids)

            matching_sections = []

            for section in sections:
                if not section.page_range or not section.item:
                    continue

                section_start, section_end = section.page_range

                if section_start <= end_page and section_end >= start_page:
                    matching_sections.append(str(section.item))

            records.append(
                {
                    **metadata,
                    "chunk_id": (f"{row.accession_number}_{len(records):05d}"),
                    "content": chunk.content,
                    "embedding_text": chunk.embedding_text,
                    "sections": list(dict.fromkeys(matching_sections)),
                    "page_start": start_page,
                    "page_end": end_page,
                    "element_ids": element_ids,
                    "parent_element_ids": parent_ids,
                    "source_ids": [
                        f"{row.accession_number}:{element_id}" for element_id in parent_ids
                    ],
                    "tags": sorted(set(chunk.tags or [])),
                    "has_table": any(
                        str(elements[element_id].kind).lower() == "table"
                        for element_id in parent_ids
                    ),
                    "estimated_tokens": chunk.num_tokens,
                    "actual_tokens": actual_tokens,
                }
            )

    if not records:
        raise ValueError("No non-empty chunks generated")

    identified_sections = {
        str(section.item).strip().upper()
        for section in sections
        if section.item and any(page.content.strip() for page in section.pages)
    }

    missing_sections = sorted(REQUIRED_SECTIONS - identified_sections)

    table_count = sum(str(element.kind).lower() == "table" for element in elements.values())

    notes = []

    if not any(record["has_table"] for record in records):
        notes.append("No table chunks")

    quality = {
        **metadata,
        "html_size_mb": row.html_size_mb,
        "page_count": len(pages),
        "section_count": len(sections),
        "element_count": len(elements),
        "table_element_count": table_count,
        "native_chunk_count": len(native_chunks),
        "repaired_chunk_count": repaired,
        "chunk_count": len(records),
        "table_chunk_count": sum(record["has_table"] for record in records),
        "estimated_document_tokens": sum(page.tokens or 0 for page in pages),
        "max_actual_chunk_tokens": max(record["actual_tokens"] for record in records),
        "token_violations": 0,
        "chunks_with_citations": len(records),
        "missing_sections": ", ".join(missing_sections),
        "processing_seconds": round(time.perf_counter() - start, 3),
        "quality_status": "REVIEW" if notes else "PASS",
        "quality_notes": "; ".join(notes),
    }

    validation = validate_filing(records, source_records)

    missing_ids = validation.pop("uncovered_source_ids")

    quality.update(validation)

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} uncovered substantive source elements: {missing_ids[:10]}"
        )

    if quality["quality_status"] != "PASS":
        raise ValueError(f"Unresolved quality issue: {quality['quality_notes']}")

    return records, source_records, quality


def select_manifest(pilot=False):
    companies = pd.read_csv(DATA / "companies.csv")
    manifest = pd.read_csv(DATA / "filing_manifest.csv")

    if pilot:
        companies = companies[companies["pilot"] == 1]

    manifest = manifest[manifest["ticker"].isin(companies["ticker"])].copy()

    expected = {(ticker, year) for ticker in companies["ticker"] for year in YEARS}

    actual = set(
        zip(
            manifest["ticker"],
            manifest["fiscal_year"].astype(int),
        )
    )

    if expected != actual:
        raise ValueError(
            f"Missing filings: {expected - actual}; Unexpected filings: {actual - expected}"
        )

    if manifest.duplicated(["ticker", "fiscal_year"]).any():
        raise ValueError("Duplicate company-year filings")

    if manifest["accession_number"].duplicated().any():
        raise ValueError("Duplicate accession numbers")

    return manifest.sort_values(["ticker", "fiscal_year"])


def write_jsonl(output, records):
    for record in records:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")


def preprocess(pilot=False):
    manifest = select_manifest(pilot)

    PROCESSED.mkdir(parents=True, exist_ok=True)

    suffix = "_pilot" if pilot else ""

    chunks_path = PROCESSED / f"chunks{suffix}.jsonl"
    sources_path = PROCESSED / f"sources{suffix}.jsonl"
    report_path = DATA / f"quality_report{suffix}.csv"

    chunks_temp = chunks_path.with_suffix(".jsonl.tmp")
    sources_temp = sources_path.with_suffix(".jsonl.tmp")

    report = []
    chunk_ids = set()
    total_sources = 0
    start = time.perf_counter()

    with (
        chunks_temp.open("w", encoding="utf-8") as chunks_out,
        sources_temp.open("w", encoding="utf-8") as sources_out,
    ):
        for row in manifest.itertuples(index=False):
            try:
                records, sources, quality = process_filing(row)

                ids = {record["chunk_id"] for record in records}

                if len(ids) != len(records) or ids & chunk_ids:
                    raise ValueError("Duplicate chunk IDs")

                write_jsonl(chunks_out, records)
                write_jsonl(sources_out, sources)

                chunk_ids.update(ids)
                total_sources += len(sources)
                report.append(quality)

                print(
                    f"{row.ticker} FY{row.fiscal_year}"
                    f" | Pages: {quality['page_count']}"
                    f" | Chunks: {len(records)}"
                    f" | Max tokens: "
                    f"{quality['max_actual_chunk_tokens']}"
                    f" | {quality['quality_status']}"
                    f" | {quality['processing_seconds']:.2f}s"
                )

            except Exception as error:
                report.append(
                    {
                        "ticker": row.ticker,
                        "fiscal_year": int(row.fiscal_year),
                        "accession_number": row.accession_number,
                        "quality_status": "ERROR",
                        "quality_notes": str(error),
                    }
                )

                print(f"{row.ticker} FY{row.fiscal_year} | ERROR: {error}")

    pd.DataFrame(report).to_csv(
        report_path,
        index=False,
    )

    errors = sum(row["quality_status"] == "ERROR" for row in report)

    if errors:
        chunks_temp.unlink(missing_ok=True)
        sources_temp.unlink(missing_ok=True)

        raise RuntimeError(f"{errors} filings failed. See {report_path}")

    chunks_temp.replace(chunks_path)
    sources_temp.replace(sources_path)

    print("\n===== PREPROCESSING SUMMARY =====")
    print("Filings processed:", len(report))
    print("Total chunks:", len(chunk_ids))
    print("Original source elements:", total_sources)

    for status in ["PASS", "REVIEW", "ERROR"]:
        print(
            f"{status}:",
            sum(row["quality_status"] == status for row in report),
        )

    print("Token violations: 0")
    print("Elapsed seconds:", round(time.perf_counter() - start, 2))

    print("Chunks:", chunks_path)
    print("Sources:", sources_path)
    print("Quality report:", report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess SEC filings")

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()
    preprocess(pilot=args.pilot)
