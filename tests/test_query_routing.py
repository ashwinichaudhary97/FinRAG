"""Tests for deterministic query routing."""

from src.query_routing import identify_companies, route_query


def test_company_alias():
    assert identify_companies("Apple's revenue") == ("AAPL",)


def test_multiple_companies():
    assert identify_companies("Compare Gilead and AMD") == ("GILD", "AMD")


def test_company_ticker():
    assert identify_companies("MSFT revenue") == ("MSFT",)


def test_no_company():
    assert identify_companies("What is operating income?") == ()


def test_ambiguous_single_character():
    assert identify_companies("What is a company's revenue?") == ()


def test_explicit_filing_year():
    route = route_query("Pfizer's FY2023 filing")

    assert route.tickers == ("PFE",)
    assert route.filing_years == (2023,)
    assert route.explicit_filing_year


def test_financial_fact_year():
    route = route_query("Microsoft revenue in FY2024")

    assert route.requested_years == (2024,)
    assert route.filing_years == (2024, 2025)
    assert not route.explicit_filing_year


def test_year_range():
    route = route_query("JPMorgan net income from FY2023 through FY2025")

    assert route.requested_years == (2023, 2024, 2025)
    assert route.filing_years == (2023, 2024, 2025)


def test_future_year():
    route = route_query("Tesla deliveries in FY2030")

    assert route.outside_corpus


def test_missing_year():
    route = route_query("Apple revenue")

    assert route.filing_years == ()
    assert not route.outside_corpus


def test_historical_fact_year():
    route = route_query("Apple revenue in FY2022")

    assert route.filing_years == (2023, 2024, 2025)
    assert not route.outside_corpus


def test_per_company_filter():
    route = route_query("Compare Visa and American Express in FY2025")

    filters = route.filters("AXP")

    assert filters.tickers == ("AXP",)
    assert filters.filing_years == (2025,)


def test_unsupported_filing_year():
    route = route_query("Apple FY2022 filing")

    assert route.outside_corpus


def test_curly_apostrophe():
    route = route_query("McDonald\u2019s FY2025 revenue")

    assert route.tickers == ("MCD",)
