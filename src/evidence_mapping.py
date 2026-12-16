import argparse
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[*_`]", "", text)
    return " ".join(text.split())


def matches(text, terms):
    text = normalize(text)

    for term in terms:
        term = normalize(term)

        if not term:
            return False

        if (
            re.search(
                r"(?<!\w)" + re.escape(term) + r"(?!\w)",
                text,
            )
            is None
        ):
            return False

    return True


def find_candidates(accession, terms):
    sources = [
        record
        for record in read_jsonl(PROCESSED / "sources.jsonl")
        if record["accession_number"] == accession and matches(record["content"], terms)
    ]

    source_ids = {record["source_id"] for record in sources}

    candidates = []

    for record in read_jsonl(PROCESSED / "chunks.jsonl"):
        if record["accession_number"] != accession:
            continue

        direct = matches(record["content"], terms)
        parent = bool(source_ids.intersection(record["source_ids"]))

        if not direct and not parent:
            continue

        candidates.append(
            {
                "chunk_id": record["chunk_id"],
                "source_ids": record["source_ids"],
                "page_start": record["page_start"],
                "page_end": record["page_end"],
                "content_match": direct,
                "parent_match": parent,
                "content": record["content"],
                "embedding_text": record["embedding_text"],
            }
        )

    candidates.sort(
        key=lambda record: (
            not record["content_match"],
            record["chunk_id"],
        )
    )

    return sources, candidates


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--accession", required=True)
    parser.add_argument("--terms", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=10)

    args = parser.parse_args()

    if args.limit < 1 or not all(normalize(term) for term in args.terms):
        parser.error("Provide nonempty terms and a positive limit.")

    sources, candidates = find_candidates(
        args.accession,
        args.terms,
    )

    print(f"Accession: {args.accession}")
    print(f"Search terms: {args.terms}")
    print(f"Matching sources: {len(sources)}")

    for source in sources:
        print(f"\nSource: {source['source_id']}")
        print(f"Kind: {source['kind']}")
        print(f"Pages: {source['page_start']}-{source['page_end']}")

    direct_count = sum(record["content_match"] for record in candidates)

    print(f"\nCandidate chunks: {len(candidates)}")
    print(f"Direct content matches: {direct_count}")
    print(f"Parent-only matches: {len(candidates) - direct_count}")

    for record in candidates[: args.limit]:
        print(f"\n--- {record['chunk_id']} ---")
        print(f"Content match: {record['content_match']}")
        print(f"Parent match: {record['parent_match']}")
        print(f"Source IDs: {record['source_ids']}")
        print(record["embedding_text"])

    print(f"\nCandidates displayed: {min(args.limit, len(candidates))}")

    print("Candidate discovery only; relevance not verified.")


if __name__ == "__main__":
    main()
