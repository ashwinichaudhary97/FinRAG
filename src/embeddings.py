import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def generate_embeddings(dataset, output, batch_size, pilot):
    started = time.perf_counter()

    metadata = json.loads((dataset / "data/dataset_metadata.json").read_text(encoding="utf-8-sig"))

    relative_path = "data/processed/chunks.jsonl"
    chunks_path = dataset / relative_path

    if sha256(chunks_path) != metadata["files"][relative_path]["sha256"]:
        raise ValueError("Corpus checksum mismatch")

    records = []
    with chunks_path.open(encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    if len(records) != metadata["chunks"]:
        raise ValueError("Corpus chunk count mismatch")

    ids = [record["chunk_id"] for record in records]

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chunk IDs")

    if pilot:
        indices = np.linspace(0, len(records) - 1, 512, dtype=int)
        records = [records[index] for index in indices]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    model = SentenceTransformer(
        metadata["embedding_model"],
        revision=metadata["embedding_model_revision"],
        device="cuda:0",
    )

    limit = metadata["max_sequence_length"]

    if model.max_seq_length < limit:
        raise ValueError("Model sequence limit below corpus limit")

    model.max_seq_length = limit

    dimension = metadata["embedding_dimension"]

    if model.get_sentence_embedding_dimension() != dimension:
        raise ValueError("Unexpected embedding dimension")

    texts = [record["embedding_text"] for record in records]
    ids = [record["chunk_id"] for record in records]

    print(f"Model: {metadata['embedding_model']}", flush=True)
    print(f"Revision: {metadata['embedding_model_revision']}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Chunks: {len(texts):,}", flush=True)
    print(f"Batch size: {batch_size}", flush=True)

    for start in range(0, len(texts), 256):
        end = start + 256
        encoded = model.tokenizer(
            texts[start:end],
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
            verbose=False,
        )

        for record, length in zip(records[start:end], encoded["length"], strict=True):
            if length > limit or length != record["actual_tokens"]:
                raise ValueError(f"Token validation failed: {record['chunk_id']}")

    print("PASS: Token lengths verified", flush=True)

    torch.cuda.reset_peak_memory_stats()
    encode_started = time.perf_counter()

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
        precision="float32",
    )

    torch.cuda.synchronize()
    encode_seconds = time.perf_counter() - encode_started

    expected_shape = (len(records), dimension)

    if vectors.shape != expected_shape:
        raise ValueError(f"Unexpected shape: {vectors.shape}")

    if vectors.dtype != np.float32:
        raise ValueError(f"Unexpected dtype: {vectors.dtype}")

    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embeddings detected")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5, rtol=0):
        raise ValueError("Embedding normalization failed")

    output.mkdir(parents=True, exist_ok=True)

    vector_path = output / "embeddings.npy"
    ids_path = output / "chunk_ids.json"

    np.save(vector_path, vectors, allow_pickle=False)
    ids_path.write_text(json.dumps(ids, indent=2), encoding="utf-8")

    report = {
        "dataset_version": metadata["dataset_version"],
        "pilot": pilot,
        "model": metadata["embedding_model"],
        "model_revision": metadata["embedding_model_revision"],
        "corpus_sha256": sha256(chunks_path),
        "embedding_count": len(records),
        "dimension": dimension,
        "dtype": str(vectors.dtype),
        "normalized": True,
        "batch_size": batch_size,
        "gpu": torch.cuda.get_device_name(0),
        "encode_seconds": round(encode_seconds, 2),
        "chunks_per_second": round(len(records) / encode_seconds, 2),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        "versions": {
            package: version(package)
            for package in [
                "torch",
                "transformers",
                "sentence-transformers",
                "numpy",
            ]
        },
        "files": {
            path.name: {
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in [vector_path, ids_path]
        },
    }

    (output / "embedding_metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print("ALL CHECKS PASSED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    generate_embeddings(
        args.dataset,
        args.output,
        args.batch_size,
        args.pilot,
    )


if __name__ == "__main__":
    main()
