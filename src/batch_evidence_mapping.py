import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return " ".join(re.findall(r"\w+", text))


def evidence_terms(excerpt):
    lines = [normalize(line) for line in excerpt.splitlines() if normalize(line)]

    if len(lines) == 1:
        return lines

    # Selected financial rows appear at the end of
    # our current evidence excerpts.
    return lines[-1:]


def contains(text, terms):
    padded = f" {text} "
    return all(f" {term} " in padded for term in terms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    gold = list(read_jsonl(args.gold))
    groups = []

    for question in gold:
        for group in question["evidence_groups"]:
            for evidence in group["alternatives"]:
                groups.append(
                    {
                        "question_id": question["question_id"],
                        "group_id": group["group_id"],
                        "evidence_id": evidence["evidence_id"],
                        "accession": evidence["accession_number"],
                        "required_fact": group["required_fact"],
                        "excerpt": evidence["excerpt"],
                        "terms": evidence_terms(evidence["excerpt"]),
                    }
                )

    by_accession = defaultdict(list)

    for index, group in enumerate(groups):
        by_accession[group["accession"]].append(index)

    source_matches = defaultdict(set)

    for source in read_jsonl(args.processed / "sources.jsonl"):
        indexes = by_accession.get(source["accession_number"])

        if not indexes:
            continue

        content = normalize(source["content"])

        for index in indexes:
            if contains(content, groups[index]["terms"]):
                source_matches[index].add(source["source_id"])

    candidates = defaultdict(list)

    for chunk in read_jsonl(args.processed / "chunks.jsonl"):
        indexes = by_accession.get(chunk["accession_number"])

        if not indexes:
            continue

        content = normalize(chunk["content"])
        source_ids = set(chunk["source_ids"])

        for index in indexes:
            direct = contains(content, groups[index]["terms"])
            parent = bool(source_ids & source_matches[index])

            if direct or parent:
                candidates[index].append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "direct_match": direct,
                        "parent_match": parent,
                        "source_ids": chunk["source_ids"],
                        "verification_status": "pending",
                    }
                )

    args.output.mkdir(parents=True, exist_ok=True)

    output = args.output / "evidence_candidates.jsonl"

    direct_groups = 0
    parent_groups = 0
    unmatched_groups = 0
    total_candidates = 0

    print(f"{'Evidence group':<20}{'Sources':>9}{'Direct':>9}{'Parent only':>14}")

    with output.open("w", encoding="utf-8") as file:
        for index, group in enumerate(groups):
            matches = candidates[index]
            direct = sum(c["direct_match"] for c in matches)
            parent_only = sum(c["parent_match"] and not c["direct_match"] for c in matches)

            direct_groups += bool(direct)
            parent_groups += bool(parent_only)
            unmatched_groups += not bool(matches)
            total_candidates += len(matches)

            record = {
                **group,
                "matching_source_ids": sorted(source_matches[index]),
                "direct_matches": direct,
                "parent_only_matches": parent_only,
                "candidates": matches,
            }

            file.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(
                f"{group['group_id']:<20}"
                f"{len(source_matches[index]):>9}"
                f"{direct:>9}"
                f"{parent_only:>14}"
            )

            if not matches:
                print(f"  UNMATCHED: {group['required_fact']}")

    print("\nEvidence alternatives:", len(groups))
    print("Alternatives with direct matches:", direct_groups)
    print("Alternatives with parent-only candidates:", parent_groups)
    print("Unmatched alternatives:", unmatched_groups)
    print("Total candidate pairs:", total_candidates)
    print("Saved:", output)
    print("Candidate discovery completed; relevance not yet verified.")


if __name__ == "__main__":
    main()
