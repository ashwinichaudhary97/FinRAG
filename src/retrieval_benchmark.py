"""Execute reproducible retrieval benchmarks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.query_routing import route_query
from src.retrieval import Retriever

BASELINES = {
    "B0": "bm25",
    "B1": "dense",
    "B2": "hybrid",
    "B3": "hybrid_rerank",
}


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--routing",
        choices=["none", "automatic"],
        default="automatic",
    )
    args = parser.parse_args()

    if args.limit < 20 or args.threads < 1:
        parser.error("Require limit >= 20 and threads >= 1.")

    gold = [row for row in read_jsonl(args.gold) if row["split"] == args.split]

    if not gold:
        raise ValueError("No questions in selected split")

    ids = [row["question_id"] for row in gold]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs")

    if any(row["verification_status"] != "verified" for row in gold):
        raise ValueError("Unverified golden questions")

    import torch

    torch.set_num_threads(args.threads)

    retriever = Retriever(device=args.device)

    print("Warming up retrieval models...", flush=True)
    retriever.warmup()

    args.output.mkdir(parents=True, exist_ok=True)

    output = args.output / "retrieval_results.jsonl"
    temporary = output.with_suffix(".tmp")

    executions = 0

    with temporary.open("w", encoding="utf-8") as file:
        for question in gold:
            qid = question["question_id"]
            text = question["question"]

            route = route_query(text)

            filters = route.filters() if args.routing == "automatic" else None

            for baseline, method in BASELINES.items():
                result = retriever.search(
                    text,
                    method=method,
                    filters=filters,
                    limit=args.limit,
                    candidate_limit=args.limit,
                )

                chunk_ids = [hit.chunk_id for hit in result.hits]

                if len(chunk_ids) != len(set(chunk_ids)):
                    raise RuntimeError(f"Duplicate retrieved chunks: {qid}/{baseline}")

                record = {
                    "question_id": qid,
                    "split": args.split,
                    "experiment": args.routing,
                    "baseline": baseline,
                    "method": method,
                    "question": text,
                    "route": asdict(route),
                    "filters": asdict(filters) if filters else None,
                    "chunk_ids": chunk_ids,
                    "candidate_count": result.candidate_count,
                    "dense_encoding_ms": result.dense_encoding_ms,
                    "sparse_encoding_ms": result.sparse_encoding_ms,
                    "search_ms": result.search_ms,
                    "rerank_ms": result.rerank_ms,
                    "total_ms": result.total_ms,
                    "truncated_pairs": result.truncated_pairs,
                    "hits": [
                        {
                            "chunk_id": hit.chunk_id,
                            "ticker": hit.payload["ticker"],
                            "fiscal_year": hit.payload["fiscal_year"],
                            "source_ids": hit.payload["source_ids"],
                            "retrieval_score": hit.retrieval_score,
                            "retrieval_rank": hit.retrieval_rank,
                            "reranker_score": hit.reranker_score,
                        }
                        for hit in result.hits
                    ],
                }

                file.write(json.dumps(record) + "\n")
                file.flush()

                executions += 1

                print(
                    f"{qid} {baseline}: {len(chunk_ids)} chunks, {result.total_ms:.2f} ms",
                    flush=True,
                )

    expected = len(gold) * len(BASELINES)

    if executions != expected:
        raise RuntimeError("Incomplete benchmark execution")

    temporary.replace(output)

    print("\nQuestions:", len(gold))
    print("Baselines:", len(BASELINES))
    print("Executions:", executions)
    print("Routing:", args.routing)
    print("Device:", args.device)
    print("Saved:", output)


if __name__ == "__main__":
    main()
