import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--corpus-version", default="1.0.0")
    args = parser.parse_args()

    records = read_jsonl(args.candidates)
    review = json.loads(args.review.read_text(encoding="utf-8-sig"))

    approved = {(row["group_id"], row["chunk_id"]) for row in review["approved"]}

    qrels = []
    covered = set()
    seen = set()

    for record in records:
        for candidate in record["candidates"]:
            key = (record["group_id"], candidate["chunk_id"])

            if key not in approved:
                continue

            if not candidate["direct_match"]:
                raise ValueError(f"Not a direct match: {key}")

            if key in seen:
                raise ValueError(f"Duplicate judgment: {key}")

            seen.add(key)
            covered.add(record["group_id"])

            qrels.append(
                {
                    "question_id": record["question_id"],
                    "chunk_id": candidate["chunk_id"],
                    "source_ids": candidate["source_ids"],
                    "evidence_group_ids": [record["group_id"]],
                    "evidence_ids": [record["evidence_id"]],
                    "relevance": 2,
                    "context_complete": True,
                    "corpus_version": args.corpus_version,
                    "verification_status": "verified",
                    "notes": "Reviewed direct evidence match",
                }
            )

    if seen != approved:
        raise ValueError("Approved candidates missing")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as file:
        for row in qrels:
            file.write(json.dumps(row) + "\n")

    all_groups = {row["group_id"] for row in records}

    print("Verified judgments:", len(qrels))
    print("Covered evidence groups:", len(covered))
    print("Total evidence groups:", len(all_groups))
    print("Uncovered groups:", sorted(all_groups - covered))
    print("Unique chunks:", len({r["chunk_id"] for r in qrels}))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
