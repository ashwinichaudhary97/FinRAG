# Corpus and Preprocessing

## Corpus Composition

| Sector | Companies |
| --- | --- |
| Technology | AAPL, ADBE, AMD, CRM, MSFT, NVDA, ORCL |
| Financials | AXP, BAC, BLK, GS, JPM, PYPL, V |
| Healthcare | ABT, CVS, GILD, JNJ, LLY, PFE, UNH |
| Consumer Discretionary | AMZN, F, HD, MCD, NKE, SBUX, TSLA |
| Energy | COP, EOG, HAL, OXY, SLB, VLO, XOM |

Curated three fiscal years of annual filings per company.
Identified fiscal years using inline XBRL metadata.

## Chunking Configuration

| Parameter | Value |
| --- | --- |
| Strategy | Table-aware chunking |
| Parser | SEC2MD 0.1.25 |
| Estimated chunk size | 384 tokens |
| Estimated overlap | 64 tokens |
| Estimated table token budget | 384 |
| Actual token limit | 512 |
| Tokenizer | BAAI/bge-small-en-v1.5 |

- Preserved table headers, financial values and source references.
- Applied tokenizer-based validation without silent truncation.
- Retained original source elements separately from retrieval chunks.

## Validation Results

| Metric | Result |
| --- | ---: |
| Validated filings | 105/105 |
| Substantive source elements | 72,069 |
| Source-element ID coverage | 100% |
| Unresolved source references | 0 |
| Duplicate chunk IDs | 0 |
| Token count mismatches | 0 |
| Mean chunk tokens | 360.72 |
| P95 chunk tokens | 425 |
| Maximum chunk tokens | 512 |
| Preprocessing wall time | 481.79 s |
| Processed corpus size | 235.26 MiB |

Audited nine financial tables across all five sectors against
original SEC HTML extracts and linked retrieval chunks.

## Limitations

- Source-element ID coverage measured structural coverage,
  not complete raw-document extraction accuracy.
- Table fragments retained financial values but could lack
  secondary headers or reporting-scope qualifiers.
- Parser-derived section labels remained approximate.
- Corpus selection favored supported document layouts.

## Reproducibility

Froze dataset v1.0.0 with SHA-256 checksums and a pinned
tokenizer revision.

| Artifact | Purpose |
| --- | --- |
| [Companies](../data/companies.csv) | Corpus selection |
| [Filing manifest](../data/filing_manifest.csv) | SEC source references |
| [Corpus summary](../data/corpus_summary.csv) | Sector-level statistics |
| [Quality report](../data/quality_report.csv) | Filing-level validation |
| [Dataset metadata](../data/dataset_metadata.json) | Version and checksums |
