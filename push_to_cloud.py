"""One-time zero-quota migration: copy all vectors + payloads from local qdrant_db/ to Qdrant Cloud."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from qdrant_store import COLLECTION_NAME, QDRANT_PATH, ensure_collection

PROJECT_ROOT = Path(__file__).resolve().parent
BATCH_SIZE = 128

load_dotenv(PROJECT_ROOT / ".env")


def main() -> None:
    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    if not url:
        print(
            "Missing QDRANT_URL in .env.\n"
            "Create a free cluster at https://cloud.qdrant.io, then set QDRANT_URL and QDRANT_API_KEY in `.env`.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not QDRANT_PATH.exists():
        print(f"No local database found at {QDRANT_PATH}.", file=sys.stderr)
        sys.exit(1)

    local = QdrantClient(path=str(QDRANT_PATH))
    remote = QdrantClient(url=url, api_key=api_key, timeout=60)
    try:
        if not local.collection_exists(COLLECTION_NAME):
            print(f"Local collection '{COLLECTION_NAME}' not found.", file=sys.stderr)
            sys.exit(1)

        info = local.get_collection(COLLECTION_NAME)
        vector_size = info.config.params.vectors.size
        total_local = info.points_count
        print(f"Local collection '{COLLECTION_NAME}': {total_local} points (dim={vector_size})")
        print(f"Pushing to Qdrant Cloud ({url}) with ZERO embedding API calls...")

        ensure_collection(remote, vector_size=vector_size, collection_name=COLLECTION_NAME)

        offset = None
        pushed = 0
        while True:
            records, offset = local.scroll(
                collection_name=COLLECTION_NAME,
                limit=BATCH_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if not records:
                break
            points = [
                models.PointStruct(id=r.id, vector=r.vector, payload=r.payload)
                for r in records
            ]
            remote.upsert(collection_name=COLLECTION_NAME, points=points)
            pushed += len(points)
            print(f"  Pushed {pushed}/{total_local} points...")
            if offset is None:
                break

        remote_count = remote.count(COLLECTION_NAME).count
        print(f"\nDone! Remote '{COLLECTION_NAME}' now has {remote_count} points.")
    finally:
        local.close()
        remote.close()


if __name__ == "__main__":
    main()
