"""Deterministic company and fiscal-year query routing."""

import re
from dataclasses import dataclass

from src.retrieval import SearchFilters

CORPUS_YEARS = (2023, 2024, 2025)

COMPANY_ALIASES = {
    "AAPL": ("Apple", "Apple Inc"),
    "MSFT": ("Microsoft",),
    "NVDA": ("NVIDIA",),
    "AMD": ("AMD", "Advanced Micro Devices"),
    "CRM": ("Salesforce",),
    "ORCL": ("Oracle",),
    "ADBE": ("Adobe",),
    "JPM": ("JPMorgan", "JP Morgan", "J.P. Morgan", "JPMorgan Chase"),
    "BAC": ("Bank of America",),
    "GS": ("Goldman Sachs",),
    "BLK": ("BlackRock",),
    "V": ("Visa",),
    "PYPL": ("PayPal",),
    "AXP": ("American Express", "AmEx"),
    "UNH": ("UnitedHealth", "UnitedHealth Group"),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J"),
    "PFE": ("Pfizer",),
    "ABT": ("Abbott", "Abbott Laboratories"),
    "GILD": ("Gilead", "Gilead Sciences"),
    "LLY": ("Eli Lilly", "Lilly"),
    "CVS": ("CVS", "CVS Health"),
    "AMZN": ("Amazon",),
    "TSLA": ("Tesla",),
    "HD": ("Home Depot",),
    "MCD": ("McDonald's", "McDonalds", "McDonald"),
    "NKE": ("Nike",),
    "SBUX": ("Starbucks",),
    "F": ("Ford", "Ford Motor"),
    "XOM": ("ExxonMobil", "Exxon Mobil", "Exxon"),
    "EOG": ("EOG Resources", "EOG"),
    "COP": ("ConocoPhillips",),
    "OXY": ("Occidental Petroleum", "Occidental"),
    "SLB": ("Schlumberger", "SLB"),
    "HAL": ("Halliburton",),
    "VLO": ("Valero", "Valero Energy"),
}

YEAR_PATTERN = re.compile(
    r"\b(?:FY\s*|fiscal\s+year\s+)?(20\d{2})\b",
    re.IGNORECASE,
)

RANGE_PATTERN = re.compile(
    r"\b(?:FY\s*)?(20\d{2})\s*"
    r"(?:through|to|[-\u2013\u2014])\s*"
    r"(?:FY\s*)?(20\d{2})\b",
    re.IGNORECASE,
)

FILING_YEAR_PATTERN = re.compile(
    r"\b(?:FY\s*|fiscal\s+year\s+)?(20\d{2})"
    r"\s+(?:filing|10-K|annual report)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryRoute:
    tickers: tuple[str, ...]
    requested_years: tuple[int, ...]
    filing_years: tuple[int, ...]
    explicit_filing_year: bool
    outside_corpus: bool

    def filters(self, ticker: str | None = None) -> SearchFilters:
        return SearchFilters(
            tickers=(ticker,) if ticker else self.tickers,
            filing_years=self.filing_years,
        )


def identify_companies(question: str) -> tuple[str, ...]:
    matches = []

    for ticker, aliases in COMPANY_ALIASES.items():
        positions = []

        for alias in aliases:
            match = re.search(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                question,
                re.IGNORECASE,
            )

            if match:
                positions.append(match.start())

        # Avoid ambiguous one-character ticker matches.
        if len(ticker) >= 2:
            match = re.search(
                rf"(?<!\w){re.escape(ticker)}(?!\w)",
                question,
            )

            if match:
                positions.append(match.start())

        if positions:
            matches.append((min(positions), ticker))

    return tuple(ticker for _, ticker in sorted(matches))


def route_query(question: str) -> QueryRoute:
    question = question.replace("\u2019", "'")

    tickers = identify_companies(question)

    years = {int(match) for match in YEAR_PATTERN.findall(question)}

    for start, end in RANGE_PATTERN.findall(question):
        start, end = int(start), int(end)

        if start <= end:
            years.update(range(start, end + 1))

    requested = tuple(sorted(years))

    explicit = {int(match) for match in FILING_YEAR_PATTERN.findall(question)}

    outside = bool(requested and min(requested) > max(CORPUS_YEARS))

    if explicit:
        filing_years = tuple(year for year in CORPUS_YEARS if year in explicit)

        outside = not filing_years

    elif requested and not outside:
        filing_years = tuple(year for year in CORPUS_YEARS if year >= min(requested))

    else:
        filing_years = ()

    return QueryRoute(
        tickers=tickers,
        requested_years=requested,
        filing_years=filing_years,
        explicit_filing_year=bool(explicit),
        outside_corpus=outside,
    )
