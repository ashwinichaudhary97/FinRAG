import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

COLLECTION = "finrag_v1"
SPARSE_MODEL = "Qdrant/bm25"
BATCH_SIZE = 256


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_file(path, expected):
    if path.stat().st_size != expected["size_bytes"]:
        raise ValueError(f"Size mismatch: {path}")

    if sha256(path) != expected["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")


def build_index(dataset, embeddings, output, url):
    started = time.perf_counter()

    corpus = json.loads((dataset / "data/dataset_metadata.json").read_text(encoding="utf-8-sig"))

    embedding_meta = json.loads((embeddings / "embedding_metadata.json").read_text())

    if embedding_meta["pilot"]:
        raise ValueError("Pilot embeddings cannot be indexed")

    for key in ["dataset_version"]:
        if corpus[key] != embedding_meta[key]:
            raise ValueError(f"Metadata mismatch: {key}")

    if corpus["embedding_model"] != embedding_meta["model"]:
        raise ValueError("Embedding model mismatch")

    if corpus["embedding_model_revision"] != embedding_meta["model_revision"]:
        raise ValueError("Embedding revision mismatch")

    relative_path = "data/processed/chunks.jsonl"
    chunks_path = dataset / relative_path

    verify_file(chunks_path, corpus["files"][relative_path])

    if embedding_meta["corpus_sha256"] != corpus["files"][relative_path]["sha256"]:
        raise ValueError("Embedding corpus mismatch")

    for name, expected in embedding_meta["files"].items():
        verify_file(embeddings / name, expected)

    records = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines()]

    ids = json.loads((embeddings / "chunk_ids.json").read_text())

    vectors = np.load(
        embeddings / "embeddings.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    if ids != [record["chunk_id"] for record in records]:
        raise ValueError("Chunk and embedding alignment mismatch")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs")

    expected_shape = (
        corpus["chunks"],
        corpus["embedding_dimension"],
    )

    if vectors.shape != expected_shape:
        raise ValueError("Embedding shape mismatch")

    if len(records) != corpus["chunks"]:
        raise ValueError("Corpus count mismatch")

    if vectors.dtype != np.float32:
        raise ValueError("Embedding precision mismatch")

    print("PASS: Artifact integrity and alignment", flush=True)

    sparse_model = SparseTextEmbedding(
        model_name=SPARSE_MODEL,
        cache_dir=str(output / "model_cache"),
    )

    client = QdrantClient(url=url, timeout=120)

    if client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Collection already exists: {COLLECTION}. Inspect it before rebuilding."
        )

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=corpus["embedding_dimension"],
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
        hnsw_config=models.HnswConfigDiff(
            m=16,
            ef_construct=100,
        ),
    )

    payload_indexes = {
        "ticker": models.PayloadSchemaType.KEYWORD,
        "fiscal_year": models.PayloadSchemaType.INTEGER,
        "sector": models.PayloadSchemaType.KEYWORD,
        "accession_number": models.PayloadSchemaType.KEYWORD,
    }

    for field, schema in payload_indexes.items():
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name=field,
            field_schema=schema,
            wait=True,
        )

    print("PASS: Collection and payload indexes created", flush=True)

    indexing_started = time.perf_counter()
    sparse_seconds = 0.0
    upload_seconds = 0.0
    sparse_nonzero = 0

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]

        sparse_started = time.perf_counter()

        sparse_vectors = list(sparse_model.embed([record["embedding_text"] for record in batch]))

        sparse_seconds += time.perf_counter() - sparse_started

        points = []

        for offset, (record, sparse) in enumerate(zip(batch, sparse_vectors, strict=True)):
            index = start + offset

            if (
                len(sparse.indices) == 0
                or len(sparse.indices) != len(sparse.values)
                or len(set(sparse.indices)) != len(sparse.indices)
                or not np.isfinite(sparse.values).all()
            ):
                raise ValueError(f"Invalid sparse vector: {record['chunk_id']}")

            sparse_nonzero += len(sparse.indices)

            payload = {key: value for key, value in record.items() if key != "embedding_text"}

            points.append(
                models.PointStruct(
                    id=index,
                    vector={
                        "dense": vectors[index].tolist(),
                        "sparse": models.SparseVector(
                            indices=sparse.indices.tolist(),
                            values=sparse.values.tolist(),
                        ),
                    },
                    payload=payload,
                )
            )

        upload_started = time.perf_counter()

        client.upsert(
            collection_name=COLLECTION,
            points=points,
            wait=True,
        )

        upload_seconds += time.perf_counter() - upload_started

        completed = start + len(batch)

        if completed % (BATCH_SIZE * 10) == 0 or completed == len(records):
            print(
                f"Indexed: {completed:,}/{len(records):,}",
                flush=True,
            )

    deadline = time.monotonic() + 600

    while True:
        info = client.get_collection(COLLECTION)

        if info.status == models.CollectionStatus.GREEN:
            break

        if info.status == models.CollectionStatus.RED:
            raise RuntimeError("Collection optimization failed")

        if time.monotonic() >= deadline:
            raise TimeoutError("Collection optimization timed out")

        time.sleep(5)

    count = client.count(COLLECTION, exact=True).count

    if count != len(records):
        raise ValueError(f"Indexed point count mismatch: {count}")

    indexing_seconds = time.perf_counter() - indexing_started

    report = {
        "dataset_version": corpus["dataset_version"],
        "collection": COLLECTION,
        "points": count,
        "dense_model": corpus["embedding_model"],
        "dense_model_revision": corpus["embedding_model_revision"],
        "dense_dimension": corpus["embedding_dimension"],
        "dense_similarity": "cosine",
        "sparse_model": SPARSE_MODEL,
        "sparse_modifier": "idf",
        "mean_sparse_nonzero": round(sparse_nonzero / count, 2),
        "hnsw_m": 16,
        "hnsw_ef_construct": 100,
        "payload_indexes": list(payload_indexes),
        "indexed_vectors_count": info.indexed_vectors_count,
        "batch_size": BATCH_SIZE,
        "sparse_encoding_seconds": round(sparse_seconds, 2),
        "upload_seconds": round(upload_seconds, 2),
        "indexing_seconds": round(indexing_seconds, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        "corpus_sha256": embedding_meta["corpus_sha256"],
        "embeddings_sha256": embedding_meta["files"]["embeddings.npy"]["sha256"],
        "versions": {
            package: version(package) for package in ["qdrant-client", "fastembed", "numpy"]
        },
    }

    output.mkdir(parents=True, exist_ok=True)

    (output / "index_metadata.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print("ALL CHECKS PASSED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:6333")
    args = parser.parse_args()

    build_index(
        args.dataset,
        args.embeddings,
        args.output,
        args.url,
    )


if __name__ == "__main__":
    main()
