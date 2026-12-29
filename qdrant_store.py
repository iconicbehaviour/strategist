import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

PROJECT_ROOT = Path(__file__).resolve().parent
QDRANT_PATH = PROJECT_ROOT / "qdrant_db"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "strategist_brain")

load_dotenv(PROJECT_ROOT / ".env")


def is_cloud_mode() -> bool:
    return bool(os.getenv("QDRANT_URL", "").strip())


def get_qdrant_client() -> QdrantClient:
    """Return a Qdrant Cloud client when QDRANT_URL is set, otherwise local disk mode."""
    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    if url:
        return QdrantClient(url=url, api_key=api_key, timeout=60)
    return QdrantClient(path=str(QDRANT_PATH))


def ensure_collection(
    client: QdrantClient,
    vector_size: int,
    collection_name: str = COLLECTION_NAME,
) -> None:
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
    ensure_payload_indexes(client, collection_name=collection_name)


def ensure_payload_indexes(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Create keyword indexes on Qdrant Cloud/server (no-op in local disk mode)."""
    if not is_cloud_mode():
        return
    for field_name in ("metadata.course_id", "metadata.source_file", "metadata.format"):
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            # Index may already exist or backend may not support it.
            pass


def delete_source_points(
    client: QdrantClient,
    course_id: str,
    source_file: str,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Delete all vectors belonging to a specific (course_id, source_file)."""
    if not client.collection_exists(collection_name):
        return
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.course_id",
                        match=models.MatchValue(value=course_id),
                    ),
                    models.FieldCondition(
                        key="metadata.source_file",
                        match=models.MatchValue(value=source_file),
                    ),
                ]
            )
        ),
    )


def describe_backend() -> str:
    url = os.getenv("QDRANT_URL", "").strip()
    if url:
        return f"Qdrant Cloud ({url})"
    return f"Local disk ({QDRANT_PATH})"
