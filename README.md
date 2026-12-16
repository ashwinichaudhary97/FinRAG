# FinRAG

An evidence-grounded financial research assistant using Retrieval-Augmented
Generation over SEC 10-K filings.

## Planned Scope

- 35 companies across 5 sectors
- Fiscal years 2023-2025
- 105 annual filings
- Verifiable SEC citations
- Hallucination mitigation and abstention
- Retrieval baseline comparisons
- Reproducible evaluation and failure analysis

## Development Setup

Requires Python 3.11.9 and uv.

```powershell
uv sync --locked
```

## Development Checks

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Project Status

Under development. Evaluation results and deployment links will be
published after implementation and verification.
