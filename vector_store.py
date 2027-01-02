"""Unified vector store adapter supporting local Qdrant, Qdrant Cloud, and Pinecone Starter."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from qdrant_client import models

from qdrant_store import (
    COLLECTION_NAME,
    delete_source_points,
    describe_backend as describe_qdrant,
    ensure_collection,
    get_qdrant_client,
)

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

PINECONE_DEFAULT_INDEX = "strategist-brain"
PINECONE_DEFAULT_CLOUD = "aws"
PINECONE_DEFAULT_REGION = "us-east-1"
PINECONE_UPSERT_BATCH = 32


@dataclass
class VectorRecord:
    id: str
    vector: list[float]
    page_content: str
    metadata: dict[str, Any]


def flatten_for_pinecone(page_content: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Pinecone metadata must be flat primitives or list[str] (no nested dicts or None)."""
    flat: dict[str, Any] = {"page_content": page_content}
    for key, val in metadata.items():
        if val is None:
            continue
        if isinstance(val, (str, int, float, bool)):
            flat[key] = val
        elif isinstance(val, list):
            flat[key] = [str(x) for x in val]
        else:
            flat[key] = str(val)
    return flat


def unflatten_from_pinecone(flat: dict[str, Any] | None) -> Document:
    data = dict(flat or {})
    page_content = str(data.pop("page_content", ""))
    return Document(page_content=page_content, metadata=data)


class QdrantStore:
    backend_name = "qdrant"

    def __init__(self, collection_name: str = COLLECTION_NAME) -> None:
        self.collection_name = collection_name
        self.client = get_qdrant_client()

    def describe(self) -> str:
        return describe_qdrant()

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection_name)

    def ensure(self, vector_size: int) -> None:
        ensure_collection(self.client, vector_size=vector_size, collection_name=self.collection_name)

    def count(self) -> int:
        if not self.exists():
            return 0
        return int(self.client.count(self.collection_name).count)

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        points = [
            models.PointStruct(
                id=r.id,
                vector=r.vector,
                payload={"page_content": r.page_content, "metadata": r.metadata},
            )
            for r in records
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def query(self, vector: list[float], course_id: str, limit: int) -> list[tuple[Document, float]]:
        if not self.exists():
            return []
        qdrant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.course_id",
                    match=models.MatchValue(value=course_id),
                )
            ]
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )
        hits: list[tuple[Document, float]] = []
        for pt in response.points:
            payload = pt.payload or {}
            doc = Document(
                page_content=payload.get("page_content", ""),
                metadata=payload.get("metadata") or {},
            )
            hits.append((doc, float(pt.score)))
        return hits

    def scroll_documents(self) -> list[Document]:
        if not self.exists():
            return []
        docs: list[Document] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=512,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                docs.append(
                    Document(
                        page_content=payload.get("page_content", ""),
                        metadata=payload.get("metadata") or {},
                    )
                )
            if offset is None:
                break
        return docs

    def delete_source(self, course_id: str, source_file: str) -> None:
        delete_source_points(
            self.client,
            course_id=course_id,
            source_file=source_file,
            collection_name=self.collection_name,
        )

    def delete_all(self) -> None:
        if self.exists():
            self.client.delete_collection(self.collection_name)

    def close(self) -> None:
        self.client.close()


class PineconeStore:
    backend_name = "pinecone"

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str | None = None,
        cloud: str | None = None,
        region: str | None = None,
    ) -> None:
        from pinecone import Pinecone

        self.api_key = (api_key or os.getenv("PINECONE_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError("Missing PINECONE_API_KEY.")
        self.index_name = (index_name or os.getenv("PINECONE_INDEX", PINECONE_DEFAULT_INDEX)).strip()
        self.namespace = namespace if namespace is not None else os.getenv("PINECONE_NAMESPACE", "").strip()
        self.cloud = (cloud or os.getenv("PINECONE_CLOUD", PINECONE_DEFAULT_CLOUD)).strip()
        self.region = (region or os.getenv("PINECONE_REGION", PINECONE_DEFAULT_REGION)).strip()
        self.pc = Pinecone(api_key=self.api_key)
        self._index = None

    def describe(self) -> str:
        ns = self.namespace or "default"
        return f"Pinecone ({self.index_name}, ns={ns})"

    def exists(self) -> bool:
        return bool(self.pc.has_index(self.index_name))

    def _get_index(self):
        if self._index is None:
            self._index = self.pc.Index(self.index_name)
        return self._index

    def ensure(self, vector_size: int) -> None:
        from pinecone import ServerlessSpec

        if not self.exists():
            self.pc.create_index(
                name=self.index_name,
                dimension=vector_size,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
        self._get_index()

    def count(self) -> int:
        if not self.exists():
            return 0
        stats = self._get_index().describe_index_stats()
        namespaces = getattr(stats, "namespaces", None) or {}
        if self.namespace in namespaces:
            return int(getattr(namespaces[self.namespace], "vector_count", 0))
        if not self.namespace:
            return int(getattr(stats, "total_vector_count", 0))
        return 0

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        index = self._get_index()
        for start in range(0, len(records), PINECONE_UPSERT_BATCH):
            batch = records[start : start + PINECONE_UPSERT_BATCH]
            vectors = [
                {
                    "id": r.id,
                    "values": r.vector,
                    "metadata": flatten_for_pinecone(r.page_content, r.metadata),
                }
                for r in batch
            ]
            index.upsert(vectors=vectors, namespace=self.namespace)

    def query(self, vector: list[float], course_id: str, limit: int) -> list[tuple[Document, float]]:
        if not self.exists():
            return []
        res = self._get_index().query(
            top_k=limit,
            vector=vector,
            filter={"course_id": {"$eq": course_id}},
            include_metadata=True,
            namespace=self.namespace,
        )
        hits: list[tuple[Document, float]] = []
        for match in getattr(res, "matches", []) or []:
            doc = unflatten_from_pinecone(getattr(match, "metadata", None))
            hits.append((doc, float(getattr(match, "score", 0.0))))
        return hits

    def scroll_documents(self) -> list[Document]:
        if not self.exists():
            return []
        index = self._get_index()
        all_ids: list[str] = []
        for page in index.list(limit=100, namespace=self.namespace):
            for item in getattr(page, "vectors", []) or []:
                vid = item.get("id") if isinstance(item, dict) else getattr(item, "id", item)
                if vid:
                    all_ids.append(str(vid))

        docs: list[Document] = []
        for start in range(0, len(all_ids), 100):
            batch_ids = all_ids[start : start + 100]
            fetched = index.fetch(ids=batch_ids, namespace=self.namespace)
            vectors_map = getattr(fetched, "vectors", {}) or {}
            for vec_obj in vectors_map.values():
                meta = vec_obj.get("metadata") if isinstance(vec_obj, dict) else getattr(vec_obj, "metadata", None)
                docs.append(unflatten_from_pinecone(meta))
        return docs

    def delete_source(self, course_id: str, source_file: str) -> None:
        if not self.exists():
            return
        self._get_index().delete(
            filter={
                "course_id": {"$eq": course_id},
                "source_file": {"$eq": source_file},
            },
            namespace=self.namespace,
        )

    def delete_all(self) -> None:
        if not self.exists():
            return
        self._get_index().delete(delete_all=True, namespace=self.namespace)

    def close(self) -> None:
        close_fn = getattr(self.pc, "close", None)
        if callable(close_fn):
            close_fn()


def select_backend() -> str:
    explicit = os.getenv("VECTOR_BACKEND", "").strip().lower()
    if explicit in ("pinecone", "qdrant"):
        return explicit
    if os.getenv("PINECONE_API_KEY", "").strip():
        return "pinecone"
    return "qdrant"


def get_vector_store():
    backend = select_backend()
    if backend == "pinecone":
        return PineconeStore()
    return QdrantStore()
