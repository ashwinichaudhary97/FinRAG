"""Dense, sparse, hybrid and reranked retrieval."""

import os
from dataclasses import dataclass
from functools import cached_property
from time import perf_counter
from typing import Any, Literal

from src.model_config import MODEL_NAME, MODEL_REVISION

SPARSE_MODEL = "Qdrant/bm25"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

DEFAULT_COLLECTION = "finrag_v1"
DEFAULT_URL = "http://127.0.0.1:6333"

CANDIDATE_LIMIT = 20
RERANKER_BATCH_SIZE = 16
RERANKER_MAX_LENGTH = 512

Method = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]

METHODS = {"bm25", "dense", "hybrid", "hybrid_rerank"}


@dataclass(frozen=True)
class SearchFilters:
    """Optional filing-level metadata constraints."""

    tickers: tuple[str, ...] = ()
    filing_years: tuple[int, ...] = ()
    sectors: tuple[str, ...] = ()
    accessions: tuple[str, ...] = ()

    def to_qdrant(self):
        from qdrant_client import models

        conditions = []

        for field, values in (
            ("ticker", self.tickers),
            ("fiscal_year", self.filing_years),
            ("sector", self.sectors),
            ("accession_number", self.accessions),
        ):
            if values:
                conditions.append(
                    models.FieldCondition(
                        key=field,
                        match=models.MatchAny(any=list(values)),
                    )
                )

        return models.Filter(must=conditions) if conditions else None


@dataclass
class SearchHit:
    point_id: int | str
    chunk_id: str
    payload: dict[str, Any]
    retrieval_score: float
    retrieval_rank: int
    reranker_score: float | None = None


@dataclass
class SearchResult:
    question: str
    method: Method
    hits: list[SearchHit]
    candidate_count: int
    dense_encoding_ms: float
    sparse_encoding_ms: float
    search_ms: float
    rerank_ms: float
    total_ms: float
    truncated_pairs: int


class Retriever:
    """Reusable retrieval service with lazy model initialization."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection: str | None = None,
        device: str = "cpu",
    ):
        self.url = url or os.getenv("QDRANT_URL", DEFAULT_URL)
        self.api_key = api_key or os.getenv("QDRANT_API_KEY")
        self.collection = collection or os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)
        self.device = device

    @cached_property
    def client(self):
        from qdrant_client import QdrantClient

        return QdrantClient(
            url=self.url,
            api_key=self.api_key,
            timeout=60,
        )

    @cached_property
    def dense_model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            MODEL_NAME,
            revision=MODEL_REVISION,
            device=self.device,
        )

    @cached_property
    def sparse_model(self):
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name=SPARSE_MODEL)

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(
            RERANKER_MODEL,
            revision=RERANKER_REVISION,
            device=self.device,
            max_length=RERANKER_MAX_LENGTH,
        )

    def warmup(self, method: Method = "hybrid_rerank") -> None:
        """Initialize required models and execute one warmup query."""
        self.search(
            "Financial results and business risks",
            method=method,
            limit=1,
        )

    def encode_dense(self, question: str) -> list[float]:
        import numpy as np

        text = QUERY_PREFIX + question

        token_count = len(
            self.dense_model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )["input_ids"]
        )

        if token_count > self.dense_model.max_seq_length:
            raise ValueError("Question exceeds dense model token limit.")

        vector = self.dense_model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        if vector.shape != (384,) or not np.isfinite(vector).all():
            raise RuntimeError("Invalid dense query embedding.")

        return vector.tolist()

    def encode_sparse(self, question: str):
        import numpy as np
        from qdrant_client import models

        vector = next(iter(self.sparse_model.query_embed(question)))

        if len(vector.indices) != len(vector.values):
            raise RuntimeError("Invalid sparse query embedding.")

        if not np.isfinite(vector.values).all():
            raise RuntimeError("Non-finite sparse query embedding.")

        if len(vector.indices) == 0:
            return None

        return models.SparseVector(
            indices=vector.indices.tolist(),
            values=vector.values.tolist(),
        )

    def search(
        self,
        question: str,
        method: Method = "hybrid_rerank",
        filters: SearchFilters | None = None,
        limit: int = 5,
        candidate_limit: int = CANDIDATE_LIMIT,
    ) -> SearchResult:
        from qdrant_client import models

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if method not in METHODS:
            raise ValueError(f"Unsupported retrieval method: {method}")

        if not 1 <= limit <= candidate_limit:
            raise ValueError("Require 1 <= limit <= candidate_limit.")

        started = perf_counter()

        dense_ms = 0.0
        sparse_ms = 0.0
        search_ms = 0.0
        rerank_ms = 0.0
        truncated_pairs = 0

        dense_vector = None
        sparse_vector = None

        query_filter = filters.to_qdrant() if filters else None

        if method != "bm25":
            start = perf_counter()
            dense_vector = self.encode_dense(question)
            dense_ms = (perf_counter() - start) * 1000

        if method != "dense":
            start = perf_counter()
            sparse_vector = self.encode_sparse(question)
            sparse_ms = (perf_counter() - start) * 1000

        common = {
            "collection_name": self.collection,
            "query_filter": query_filter,
            "limit": candidate_limit,
            "with_payload": True,
            "with_vectors": False,
        }

        start = perf_counter()

        if method == "bm25":
            points = (
                self.client.query_points(
                    query=sparse_vector,
                    using="sparse",
                    **common,
                ).points
                if sparse_vector is not None
                else []
            )

        elif method == "dense" or sparse_vector is None:
            points = self.client.query_points(
                query=dense_vector,
                using="dense",
                **common,
            ).points

        else:
            points = self.client.query_points(
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using="dense",
                        filter=query_filter,
                        limit=candidate_limit,
                    ),
                    models.Prefetch(
                        query=sparse_vector,
                        using="sparse",
                        filter=query_filter,
                        limit=candidate_limit,
                    ),
                ],
                query=models.FusionQuery(
                    fusion=models.Fusion.RRF,
                ),
                **common,
            ).points

        search_ms = (perf_counter() - start) * 1000

        hits = []

        for rank, point in enumerate(points, start=1):
            payload = point.payload or {}

            if not all(payload.get(key) for key in ("chunk_id", "content", "source_ids")):
                raise RuntimeError(f"Incomplete payload: {point.id}")

            hits.append(
                SearchHit(
                    point_id=point.id,
                    chunk_id=payload["chunk_id"],
                    payload=payload,
                    retrieval_score=float(point.score),
                    retrieval_rank=rank,
                )
            )

        candidate_count = len(hits)

        if method == "hybrid_rerank" and hits:
            start = perf_counter()

            hits, truncated_pairs = self._rerank(question, hits)

            rerank_ms = (perf_counter() - start) * 1000

        return SearchResult(
            question=question,
            method=method,
            hits=hits[:limit],
            candidate_count=candidate_count,
            dense_encoding_ms=dense_ms,
            sparse_encoding_ms=sparse_ms,
            search_ms=search_ms,
            rerank_ms=rerank_ms,
            total_ms=(perf_counter() - started) * 1000,
            truncated_pairs=truncated_pairs,
        )

    def _rerank(
        self,
        question: str,
        hits: list[SearchHit],
    ) -> tuple[list[SearchHit], int]:
        import numpy as np
        from torch.nn import Identity

        pairs = [(question, hit.payload["content"]) for hit in hits]

        pair_lengths = [
            len(
                self.reranker.tokenizer(
                    query,
                    passage,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False,
                )["input_ids"]
            )
            for query, passage in pairs
        ]

        truncated_pairs = sum(length > RERANKER_MAX_LENGTH for length in pair_lengths)

        scores = np.asarray(
            self.reranker.predict(
                pairs,
                batch_size=RERANKER_BATCH_SIZE,
                activation_fn=Identity(),
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        ).reshape(-1)

        if len(scores) != len(hits) or not np.isfinite(scores).all():
            raise RuntimeError("Invalid reranker scores.")

        for hit, score in zip(hits, scores, strict=True):
            hit.reranker_score = float(score)

        hits.sort(
            key=lambda hit: hit.reranker_score,
            reverse=True,
        )

        return hits, truncated_pairs
