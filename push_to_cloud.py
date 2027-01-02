"""One-time zero-quota migration: copy all vectors + payloads from local qdrant_db/ to Pinecone or Qdrant Cloud."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from qdrant_store import COLLECTION_NAME, QDRANT_PATH
from vector_store import PineconeStore, QdrantStore, VectorRecord

PROJECT_ROOT = Path(__file__).resolve().parent
BATCH_SIZE = 64

load_dotenv(PROJECT_ROOT / ".env")


def choose_target():
    if os.getenv("PINECONE_API_KEY", "").strip():
        return PineconeStore()
    if os.getenv("QDRANT_URL", "").strip():
        return QdrantStore()
    print(
        "No cloud target configured in .env.\n"
        "Set PINECONE_API_KEY (free, no card at https://app.pinecone.io) "
        "OR QDRANT_URL + QDRANT_API_KEY in `.env`.",
        file=sys.stderr,
    )
    sys.exit(1)


def main() -> None:
    if not QDRANT_PATH.exists():
        print(f"No local database found at {QDRANT_PATH}.", file=sys.stderr)
        sys.exit(1)

    target = choose_target()
    local = QdrantClient(path=str(QDRANT_PATH))
    try:
        if not local.collection_exists(COLLECTION_NAME):
            print(f"Local collection '{COLLECTION_NAME}' not found.", file=sys.stderr)
            sys.exit(1)

        info = local.get_collection(COLLECTION_NAME)
        vector_size = info.config.params.vectors.size
        total_local = info.points_count
        print(f"Source: local qdrant_db/ ({total_local} points, dim={vector_size})")
        print(f"Target: {target.describe()} (ZERO embedding API calls!)")

        target.ensure(vector_size=vector_size)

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
            batch = [
                VectorRecord(
                    id=str(r.id),
                    vector=list(r.vector),
                    page_content=(r.payload or {}).get("page_content", ""),
                    metadata=dict((r.payload or {}).get("metadata") or {}),
                )
                for r in records
            ]
            target.upsert(batch)
            pushed += len(batch)
            print(f"  Pushed {pushed}/{total_local} vectors...")
            if offset is None:
                break

        print(f"\nDone! Target {target.describe()} now reports {target.count()} vectors.")
    finally:
        local.close()
        target.close()


if __name__ == "__main__":
    main()
