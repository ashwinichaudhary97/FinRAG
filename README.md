# FinRAG

A financial retrieval-augmented generation project focused on
SEC 10-K filings, financial evidence and source-grounded answers.

## Corpus

| Metric | Value |
| --- | ---: |
| Companies | 35 |
| Industry sectors | 5 |
| Fiscal years | 2023-2025 |
| SEC 10-K filings | 105 |
| Retrieval chunks | 39,151 |
| Table-containing chunks | 17,975 |
| Substantive source-element coverage | 100% |
| Token-limit violations | 0 |

## Data Pipeline

```mermaid
flowchart LR
    A[SEC EDGAR] --> B[EdgarTools]
    B --> C[SEC2MD]
    C --> D[Table-aware chunking]
    D --> E[Token validation]
    E --> F[Validated corpus]
```

- Extracted financial text and tables from original SEC filings.
- Preserved company, fiscal year and source metadata.
- Enforced the embedding model's 512-token sequence limit.
- Retained parent-source references for financial evidence traceability.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.11 | Core implementation |
| EdgarTools | SEC filing acquisition |
| SEC2MD | Financial document parsing and chunking |
| LangChain Text Splitters | Oversized prose handling |
| Hugging Face Transformers | Tokenizer-based validation |
| uv | Dependency management |
| Ruff, Pytest | Code quality and testing |
| GitHub Actions | Continuous integration |

## Setup

```bash
git clone https://github.com/ashwinichaudhary97/FinRAG.git
cd FinRAG
uv sync --locked
```

## Documentation

- [Corpus and preprocessing](docs/preprocessing.md)
