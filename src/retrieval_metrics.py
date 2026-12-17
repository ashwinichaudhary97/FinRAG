"""Evaluate retrieval against known chunk and evidence-group judgments."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

KS = (5, 10, 20)
BASELINES = ("B0", "B1", "B2", "B3")


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def percentile(values, p):
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)

    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def dcg(grades):
    return sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))


def evaluate(chunk_ids, judgments):
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate retrieved chunk IDs")

    relevant = {cid for cid, grade in judgments.items() if grade > 0}

    metrics = {}

    for k in KS:
        retrieved = chunk_ids[:k]
        hits = sum(cid in relevant for cid in retrieved)
        judged = sum(cid in judgments for cid in retrieved)

        metrics[f"recall_at_{k}"] = hits / len(relevant) if relevant else None
        metrics[f"precision_at_{k}"] = hits / k
        metrics[f"hit_rate_at_{k}"] = float(hits > 0)
        metrics[f"judged_at_{k}"] = judged / k

    grades = [judgments.get(cid, 0) for cid in chunk_ids[:10]]

    metrics["mrr_at_10"] = next(
        (1 / rank for rank, grade in enumerate(grades, start=1) if grade > 0),
        0.0,
    )

    ideal = sorted(judgments.values(), reverse=True)[:10]
    ideal_dcg = dcg(ideal)

    metrics["ndcg_at_10"] = dcg(grades) / ideal_dcg if ideal_dcg else None

    return metrics


def evaluate_evidence(chunk_ids, required_groups, chunk_groups):
    if not required_groups:
        raise ValueError("No required evidence groups")

    metrics = {}

    for k in KS:
        covered = set()

        for cid in chunk_ids[:k]:
            covered.update(chunk_groups.get(cid, set()))

        covered &= required_groups

        metrics[f"evidence_coverage_at_{k}"] = len(covered) / len(required_groups)

        metrics[f"complete_evidence_at_{k}"] = float(covered == required_groups)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--corpus-version", default="1.0.0")
    args = parser.parse_args()

    gold = [row for row in read_jsonl(args.gold) if row["split"] == args.split]

    questions = {row["question_id"]: row for row in gold}

    if not questions or len(questions) != len(gold):
        raise ValueError("Empty gold dataset or duplicate IDs")

    if any(row["verification_status"] != "verified" for row in gold):
        raise ValueError("Unverified golden questions")

    required = {
        qid: {group["group_id"] for group in row["evidence_groups"]}
        for qid, row in questions.items()
    }

    judgments = defaultdict(dict)
    chunk_groups = defaultdict(lambda: defaultdict(set))
    mapped_groups = defaultdict(set)

    qrels = read_jsonl(args.qrels)

    for row in qrels:
        qid = row["question_id"]
        cid = row["chunk_id"]
        grade = row["relevance"]

        if qid not in questions:
            continue

        if grade not in (0, 1, 2):
            raise ValueError("Invalid relevance grade")

        if row["corpus_version"] != args.corpus_version:
            raise ValueError("Corpus version mismatch")

        if row["verification_status"] != "verified":
            raise ValueError("Unverified judgment")

        groups = set(row["evidence_group_ids"])

        if not groups <= required[qid]:
            raise ValueError(f"Unknown evidence group: {qid}")

        judgments[qid][cid] = max(grade, judgments[qid].get(cid, 0))

        if grade == 2 and row["context_complete"]:
            chunk_groups[qid][cid].update(groups)
            mapped_groups[qid].update(groups)

    results = read_jsonl(args.results)

    grouped = defaultdict(list)
    latency_groups = defaultdict(list)
    per_question = []
    seen = set()
    experiments = set()

    for row in results:
        qid = row["question_id"]
        experiment = row["experiment"]
        baseline = row["baseline"]

        if qid not in questions or baseline not in BASELINES:
            raise ValueError("Invalid retrieval result")

        if row["split"] != args.split:
            raise ValueError("Result split mismatch")

        if row["question"] != questions[qid]["question"]:
            raise ValueError(f"Question text mismatch: {qid}")

        key = (experiment, baseline, qid)

        if key in seen:
            raise ValueError(f"Duplicate result: {key}")

        seen.add(key)
        experiments.add(experiment)

        latency = float(row["total_ms"])

        if not math.isfinite(latency) or latency < 0:
            raise ValueError("Invalid retrieval latency")

        latency_groups[(experiment, baseline)].append(latency)

        if not questions[qid]["answerable"]:
            continue

        metrics = evaluate(
            row["chunk_ids"],
            judgments[qid],
        )

        evidence = evaluate_evidence(
            row["chunk_ids"],
            required[qid],
            chunk_groups[qid],
        )

        record = {
            "experiment": experiment,
            "baseline": baseline,
            "question_id": qid,
            "category": questions[qid]["category"],
            "difficulty": questions[qid]["difficulty"],
            **metrics,
            **evidence,
            "total_ms": latency,
        }

        grouped[(experiment, baseline)].append(record)
        per_question.append(record)

    expected = {
        (experiment, baseline, qid)
        for experiment in experiments
        for baseline in BASELINES
        for qid in questions
    }

    if not experiments or seen != expected:
        raise ValueError("Incomplete benchmark results")

    if not per_question:
        raise ValueError("No answerable questions evaluated")

    excluded_fields = {
        "experiment",
        "baseline",
        "question_id",
        "category",
        "difficulty",
        "total_ms",
    }

    summary = []

    for (experiment, baseline), rows in sorted(grouped.items()):
        record = {
            "experiment": experiment,
            "baseline": baseline,
            "answerable_questions": len(rows),
            "latency_questions": len(latency_groups[(experiment, baseline)]),
        }

        for name in rows[0]:
            if name in excluded_fields:
                continue

            values = [row[name] for row in rows if row[name] is not None]

            record[name] = round(100 * mean(values), 4) if values else None

        latencies = latency_groups[(experiment, baseline)]

        record["median_ms"] = round(median(latencies), 2)
        record["p95_ms"] = round(percentile(latencies, 0.95), 2)

        summary.append(record)

    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / "retrieval_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    with (args.output / "per_question_metrics.jsonl").open("w", encoding="utf-8") as file:
        for row in per_question:
            file.write(json.dumps(row) + "\n")

    total_groups = sum(len(groups) for groups in required.values())
    known_groups = sum(len(mapped_groups[qid]) for qid in questions)

    metadata = {
        "corpus_version": args.corpus_version,
        "split": args.split,
        "questions": len(questions),
        "answerable_questions": sum(row["answerable"] for row in gold),
        "required_evidence_groups": total_groups,
        "mapped_evidence_groups": known_groups,
        "executions": len(results),
        "qrels_complete": False,
        "evidence_mode": "direct_verified_single_chunk",
        "unanswerable_in_relevance_metrics": False,
        "unanswerable_in_latency_metrics": True,
        "limitations": [
            "Unjudged chunks may contain valid evidence.",
            "Chunk metrics are based on incomplete judgments.",
            "Evidence coverage uses known verified matches.",
            "Parent expansion and combined partial evidence are not scored.",
            "Abstention is evaluated separately.",
        ],
    }

    (args.output / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Questions:", len(questions))
    print("Retrieval executions:", len(results))
    print("Answerable executions:", len(per_question))
    print("Mapped evidence groups:", known_groups, "/", total_groups)

    for qid in questions:
        missing = required[qid] - mapped_groups[qid]

        if missing:
            print("Unmapped evidence:", qid, sorted(missing))

    print("\nEVIDENCE COVERAGE AND COMPLETE EVIDENCE (%)")

    print(
        f"{'Base':<5}"
        f"{'EC@5':>9}{'EC@10':>9}{'EC@20':>9}"
        f"{'CE@5':>9}{'CE@10':>9}{'CE@20':>9}"
        f"{'P95 ms':>12}"
    )

    for row in summary:
        print(
            f"{row['baseline']:<5}"
            f"{row['evidence_coverage_at_5']:>9.2f}"
            f"{row['evidence_coverage_at_10']:>9.2f}"
            f"{row['evidence_coverage_at_20']:>9.2f}"
            f"{row['complete_evidence_at_5']:>9.2f}"
            f"{row['complete_evidence_at_10']:>9.2f}"
            f"{row['complete_evidence_at_20']:>9.2f}"
            f"{row['p95_ms']:>12.2f}"
        )

    print("\nSaved:", args.output)
    print("Metrics are based on incomplete relevance judgments.")


if __name__ == "__main__":
    main()
