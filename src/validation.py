"""Structural validation for finalized SEC filing datasets."""

from src.token_budget import TOKEN_LIMIT, count_tokens


def is_substantive(source):
    kind = str(source["kind"]).strip().lower()

    return bool(source["content"].strip()) and kind not in {"image", "figure"}


def validate_filing(records, sources):
    if not records or not sources:
        raise ValueError("Empty filing dataset")

    source_ids = {source["source_id"] for source in sources}
    chunk_ids = {record["chunk_id"] for record in records}

    if len(source_ids) != len(sources):
        raise ValueError("Duplicate source IDs")

    if len(chunk_ids) != len(records):
        raise ValueError("Duplicate chunk IDs")

    substantive_ids = {source["source_id"] for source in sources if is_substantive(source)}

    if not substantive_ids:
        raise ValueError("No substantive source elements")

    referenced_ids = set()
    token_lengths = []

    for record in records:
        if not record["content"].strip():
            raise ValueError(f"Empty chunk: {record['chunk_id']}")

        refs = set(record["source_ids"])

        if not refs:
            raise ValueError(f"Missing provenance: {record['chunk_id']}")

        unresolved = refs - source_ids

        if unresolved:
            raise ValueError(f"Unresolved source IDs: {sorted(unresolved)}")

        prefix = record["accession_number"] + ":"

        if any(not ref.startswith(prefix) for ref in refs):
            raise ValueError(f"Cross-filing source reference: {record['chunk_id']}")

        actual = count_tokens(record["embedding_text"])

        if actual != record["actual_tokens"]:
            raise ValueError(f"Stored token count mismatch: {record['chunk_id']}")

        if actual > TOKEN_LIMIT:
            raise ValueError(f"Token limit exceeded: {record['chunk_id']}")

        referenced_ids.update(refs)
        token_lengths.append(actual)

    covered_ids = substantive_ids & referenced_ids
    missing_ids = substantive_ids - referenced_ids

    return {
        "source_element_count": len(source_ids),
        "substantive_source_count": len(substantive_ids),
        "excluded_source_count": len(source_ids - substantive_ids),
        "covered_source_count": len(covered_ids),
        "uncovered_source_count": len(missing_ids),
        "source_coverage_pct": (100 * len(covered_ids) / len(substantive_ids)),
        "uncovered_source_ids": sorted(missing_ids),
        "source_provenance_pct": 100.0,
        "recomputed_max_tokens": max(token_lengths),
        "token_violations": 0,
    }
