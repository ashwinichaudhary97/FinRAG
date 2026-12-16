import argparse
import csv
import re
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "filing_manifest.csv"


def normalize(text):
    return " ".join(text.split())


def load_filing(ticker, year):
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if row["ticker"] == ticker.upper() and int(row["fiscal_year"]) == year
        ]

    if len(rows) != 1:
        raise ValueError(f"Expected one filing, found {len(rows)}")

    row = rows[0]
    path = ROOT / row["local_path"]

    soup = BeautifulSoup(path.read_bytes(), "lxml")

    for node in soup.find_all(["script", "style", "ix:hidden", "ix:header"]):
        node.decompose()

    return row, soup


def matches(text, terms):
    text = normalize(text).casefold()
    return all(term.casefold() in text for term in terms)


def render_table(table):
    lines = []

    for row in table.find_all("tr"):
        if row.find_parent("table") is not table:
            continue

        cells = [
            normalize(cell.get_text(" ", strip=True))
            for cell in row.find_all(["td", "th"], recursive=False)
        ]

        if any(cells):
            lines.append(" | ".join(cells))

    return "\n".join(lines)


def inspect_filing(ticker, year, terms, mode, limit):
    filing, soup = load_filing(ticker, year)

    print(f"Company: {filing['company_name']}")
    print(f"Filing fiscal year: {year}")
    print(f"Accession: {filing['accession_number']}")
    print(f"SEC URL: {filing['filing_url']}")

    results = 0

    if mode == "table":
        for index, table in enumerate(soup.find_all("table")):
            text = render_table(table)

            if not matches(text, terms):
                continue

            results += 1

            print(f"\n--- TABLE {index} ---")
            print(f"HTML ID: {table.get('id') or 'None'}")

            context_lines = []

            for node in table.find_all_previous(["p", "div"]):
                if node.find_parent("table"):
                    continue

                if node.find(["table", "p", "div"]):
                    continue

                context = normalize(node.get_text(" ", strip=True))

                if not context or len(context) > 500:
                    continue

                context_lines.append(context)

                if len(context_lines) == 5:
                    break

            if context_lines:
                print("Preceding context:")
                for context in reversed(context_lines):
                    print(context)

            print(text)

            if results >= limit:
                break

    else:
        seen = set()

        for index, node in enumerate(soup.find_all(["p", "div"])):
            if node.find_parent("table"):
                continue

            if node.find(["p", "div", "table"]):
                continue

            text = normalize(node.get_text(" ", strip=True))

            if len(text) < 40 or text in seen:
                continue

            if not matches(text, terms):
                continue

            seen.add(text)
            results += 1

            print(f"\n--- PARAGRAPH {index} ---")
            print(f"HTML ID: {node.get('id') or 'None'}")
            print(text)

            if results >= limit:
                break

    print(f"\nMatches displayed: {results}")

    if not results:
        print("No matching evidence found for these search terms.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ticker", required=True)
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--terms", required=True, nargs="+")
    parser.add_argument(
        "--mode",
        choices=["table", "text"],
        default="table",
    )
    parser.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()

    terms = [re.sub(r"\s+", " ", term).strip() for term in args.terms]

    if args.limit < 1 or not all(terms):
        parser.error("Provide nonempty terms and a positive limit.")

    inspect_filing(
        args.ticker,
        args.year,
        terms,
        args.mode,
        args.limit,
    )


if __name__ == "__main__":
    main()
