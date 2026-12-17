from __future__ import annotations

import hashlib
import math
import re
import uuid
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from agent_fullspec.ingest.models import IngestedChunk

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from agent_fullspec.config import Settings
from agent_fullspec.models import RagChunk

VECTOR_DIM = 512
_TOKEN_RE = re.compile(r"[a-z0-9_-]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


class LocalHashEmbedder:
    """Deterministic zero-dependency 512-dim embedding using ASCII + CJK n-gram blake2b hashing."""

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * VECTOR_DIM
        normalized = text.lower()
        tokens = _TOKEN_RE.findall(normalized)
        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                features.extend(tok[i : i + 3] for i in range(len(tok) - 2))

        for run in _CJK_RE.findall(normalized):
            if len(run) == 1:
                features.append(run)
            else:
                features.extend(run[i : i + 2] for i in range(len(run) - 1))
                if len(run) >= 3:
                    features.extend(run[i : i + 3] for i in range(len(run) - 2))

        if not features:
            features = [normalized or "empty"]

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % VECTOR_DIM
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]


def build_embedder(settings: Settings) -> Embedder:
    # Real cloud embedders can be plugged here when EMBEDDING_PROVIDER != "local"
    return LocalHashEmbedder()


SAMPLE_DOCS: list[dict[str, object]] = [
    {
        "doc_id": "doc-api-runbook",
        "title": "API Resource Operating Guide",
        "content": "Resource res-api routes external traffic to res-worker and depends downstream on res-db. Verify worker queue depth before changes.",
        "tenant_id": "tenant-a",
        "resource_id": "res-api",
        "allowed_roles": ["viewer", "operator", "admin"],
    },
    {
        "doc_id": "doc-db-restricted",
        "title": "Database Maintenance Procedure",
        "content": "Resource res-db is restricted. High-risk execute actions require human approval and snapshot verification.",
        "tenant_id": "tenant-a",
        "resource_id": "res-db",
        "allowed_roles": ["operator", "admin"],
    },
    {
        "doc_id": "doc-tenant-b-secret",
        "title": "Tenant B Confidential Runbook",
        "content": "Confidential operational instructions exclusively for tenant-b resources such as res-secret-b.",
        "tenant_id": "tenant-b",
        "resource_id": "res-secret-b",
        "allowed_roles": ["operator", "admin"],
    },
]


class RagStore:
    """Qdrant vector store with mandatory tenant_id and role payload filtering."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._collection = settings.qdrant_collection
        self._client = QdrantClient(
            url=settings.qdrant_url,
            timeout=settings.http_timeout_sec,
        )
        self._embedder = build_embedder(settings)

    def health_check(self) -> bool:
        try:
            with httpx.Client(
                timeout=self._settings.http_timeout_sec,
                verify=self._settings.get_ssl_context(),
            ) as client:
                resp = client.get(f"{self._settings.qdrant_url.rstrip('/')}/readyz")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def ensure_collection(self) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection in existing:
            info = self._client.get_collection(self._collection)
            vectors_cfg = info.config.params.vectors
            current_size = getattr(vectors_cfg, "size", None)
            if current_size == VECTOR_DIM:
                return
            self._client.delete_collection(collection_name=self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )

    def reset_collection(self) -> None:
        """Delete and recreate the Qdrant collection so removed/excluded sources are purged."""
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection in existing:
            self._client.delete_collection(collection_name=self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )

    def seed_sample_docs(self) -> int:
        self.ensure_collection()
        points: list[PointStruct] = []
        for doc in SAMPLE_DOCS:
            doc_id = str(doc["doc_id"])
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc_id))
            text = f"{doc['title']} {doc['content']}"
            vector = self._embedder.embed(text)
            points.append(
                PointStruct(
                    id=point_uuid,
                    vector=vector,
                    payload=doc,
                )
            )
        self._client.upsert(collection_name=self._collection, points=points, wait=True)
        return len(points)

    def upsert_chunks(self, chunks: list[IngestedChunk], batch_size: int = 64) -> int:
        """Upsert ingested business chunks into Qdrant in bounded batches."""
        if not chunks:
            return 0
        self.ensure_collection()
        total = 0
        for idx in range(0, len(chunks), batch_size):
            batch = chunks[idx : idx + batch_size]
            points: list[PointStruct] = []
            for chunk in batch:
                point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.doc_id))
                vector = self._embedder.embed(f"{chunk.title} {chunk.content}")
                points.append(
                    PointStruct(
                        id=point_uuid,
                        vector=vector,
                        payload=chunk.model_dump(),
                    )
                )
            self._client.upsert(collection_name=self._collection, points=points, wait=True)
            total += len(points)
        return total

    def search(
        self,
        query: str,
        tenant_id: str,
        actor_role: str,
        limit: int = 5,
    ) -> list[RagChunk]:
        bounded_limit = max(1, min(limit, 20))
        query_vec = self._embedder.embed(query)
        mandatory_filter = Filter(
            must=[
                FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
                FieldCondition(key="allowed_roles", match=MatchAny(any=[actor_role])),
            ]
        )
        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vec,
            query_filter=mandatory_filter,
            limit=bounded_limit,
            with_payload=True,
        )
        chunks: list[RagChunk] = []
        for point in response.points:
            payload = point.payload or {}
            chunks.append(
                RagChunk(
                    doc_id=str(payload.get("doc_id", point.id)),
                    title=str(payload.get("title", "")),
                    content=str(payload.get("content", "")),
                    tenant_id=str(payload.get("tenant_id", "")),
                    resource_id=str(payload.get("resource_id", "")),
                    score=float(point.score),
                )
            )
        return chunks
