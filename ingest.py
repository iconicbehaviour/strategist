import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation
from pypdf import PdfReader
from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams
import trafilatura
from youtube_transcript_api import YouTubeTranscriptApi

from qdrant_store import COLLECTION_NAME, describe_backend, ensure_payload_indexes, get_qdrant_client

PROJECT_ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = PROJECT_ROOT / "courses_registry.json"
KB_DIR = PROJECT_ROOT / "knowledge_base"
RATE_WINDOW_SECONDS = 62.0
MAX_RETRIES = 6
ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

load_dotenv(PROJECT_ROOT / ".env")

BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "25"))
MAX_ITEMS_PER_MIN = int(os.getenv("EMBED_MAX_PER_MIN", "90"))

pdf_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def parse_pdf(file_path: Path, base_meta: dict) -> list[Document]:
    reader = PdfReader(str(file_path))
    docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        for chunk in pdf_splitter.split_text(text):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={**base_meta, "location": f"Page {page_num}", "format": "pdf"},
                )
            )
    return docs


def parse_pptx(file_path: Path, base_meta: dict) -> list[Document]:
    prs = Presentation(str(file_path))
    docs: list[Document] = []
    for slide_num, slide in enumerate(prs.slides, start=1):
        texts = [
            shape.text.strip()
            for shape in slide.shapes
            if hasattr(shape, "text") and shape.text.strip()
        ]
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                texts.append(f"[Speaker Notes]: {notes}")
        slide_text = "\n".join(texts)
        if slide_text:
            docs.append(
                Document(
                    page_content=slide_text,
                    metadata={**base_meta, "location": f"Slide {slide_num}", "format": "pptx"},
                )
            )
    return docs


def extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url)
    host = parsed.netloc.lower().replace("www.", "")
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid or None
    if host in ("youtube.com", "m.youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live"):
            return parts[1]
    return None


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def load_cache(cache_dir: Path, url: str) -> dict | None:
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_cache(cache_dir: Path, url: str, data: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    (cache_dir / f"{key}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_text_file(file_path: Path, base_meta: dict) -> list[Document]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    fmt = file_path.suffix.lower().lstrip(".") or "txt"
    docs: list[Document] = []
    for idx, chunk in enumerate(pdf_splitter.split_text(text), start=1):
        docs.append(
            Document(
                page_content=chunk,
                metadata={**base_meta, "location": f"Part {idx}", "format": fmt},
            )
        )
    return docs


def parse_youtube_url(url: str, video_id: str, cache_dir: Path, base_meta: dict) -> list[Document]:
    cached = load_cache(cache_dir, url)
    if cached and cached.get("segments"):
        segments = cached["segments"]
        source_label = cached.get("source_file", f"YouTube:{video_id}")
    else:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id, languages=("en", "en-US", "en-GB"))
        segments = [
            {
                "text": snippet.text.strip(),
                "start": float(snippet.start),
                "duration": float(snippet.duration),
            }
            for snippet in transcript
            if snippet.text.strip()
        ]
        source_label = f"YouTube:{video_id}"
        save_cache(cache_dir, url, {"url": url, "format": "youtube", "source_file": source_label, "segments": segments})

    if not segments:
        return []

    # Group consecutive transcript lines into ~900-char chunks with timestamp ranges.
    docs: list[Document] = []
    buf: list[str] = []
    buf_len = 0
    chunk_start = segments[0]["start"]
    chunk_end = chunk_start

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        text = " ".join(buf)
        loc = f"{format_timestamp(chunk_start)}-{format_timestamp(chunk_end)}"
        docs.append(
            Document(
                page_content=text,
                metadata={
                    **base_meta,
                    "source_file": source_label,
                    "url": url,
                    "location": loc,
                    "format": "youtube",
                },
            )
        )
        buf = []
        buf_len = 0

    for seg in segments:
        if not buf:
            chunk_start = seg["start"]
        buf.append(seg["text"])
        buf_len += len(seg["text"]) + 1
        chunk_end = seg["start"] + seg["duration"]
        if buf_len >= 900:
            flush()
    flush()
    return docs


def parse_web_url(url: str, cache_dir: Path, base_meta: dict) -> list[Document]:
    cached = load_cache(cache_dir, url)
    if cached and cached.get("text"):
        text = cached["text"]
        source_label = cached.get("source_file", url)
    else:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            raise RuntimeError("Could not download URL (blocked, offline, or paywalled).")
        meta = trafilatura.extract_metadata(downloaded)
        text = trafilatura.extract(downloaded, output_format="txt", include_links=False) or ""
        if len(text.strip()) < 150:
            raise RuntimeError("Extracted text too short (likely JS-rendered or paywalled).")
        title = meta.title.strip() if meta and meta.title else urlparse(url).netloc + urlparse(url).path
        source_label = title[:120]
        save_cache(cache_dir, url, {"url": url, "format": "web", "source_file": source_label, "text": text})

    docs: list[Document] = []
    for idx, chunk in enumerate(pdf_splitter.split_text(text), start=1):
        docs.append(
            Document(
                page_content=chunk,
                metadata={
                    **base_meta,
                    "source_file": source_label,
                    "url": url,
                    "location": f"Part {idx}",
                    "format": "web",
                },
            )
        )
    return docs


def parse_links_file(links_path: Path, cache_dir: Path, base_meta: dict) -> list[Document]:
    docs: list[Document] = []
    for raw_line in links_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        line = re.split(r"\s+#", stripped, maxsplit=1)[0].strip()
        if not line or not line.startswith(("http://", "https://")):
            continue
        yt_id = extract_youtube_id(line)
        try:
            if yt_id:
                parsed = parse_youtube_url(line, yt_id, cache_dir, base_meta)
                print(f"    [youtube] {yt_id}: {len(parsed)} chunks")
            else:
                parsed = parse_web_url(line, cache_dir, base_meta)
                print(f"    [web] {line}: {len(parsed)} chunks")
            docs.extend(parsed)
        except Exception as exc:
            print(f"    [warn] Failed fetching {line}: {exc}")
    return docs


def collect_documents(registry: dict, include_links: bool = True) -> list[Document]:
    all_docs: list[Document] = []
    skipped_files: list[Path] = []

    for course_id, course_info in registry.items():
        course_folder = KB_DIR / course_id
        if not course_folder.exists():
            print(f"[skip] Missing folder: {course_folder}")
            continue

        base_meta = {
            "course_id": course_id,
            "course_name": course_info["course_name"],
            "cognitive_lens": course_info["cognitive_lens"],
            "thinking_modes": course_info["thinking_modes"],
            "tier": "foundational",
        }
        cache_dir = course_folder / ".web_cache"

        course_docs = 0
        for file_path in sorted(course_folder.rglob("*")):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            if ".web_cache" in file_path.parts:
                continue
            if file_path.name.lower() == "links.txt":
                if include_links:
                    parsed = parse_links_file(file_path, cache_dir, base_meta)
                    all_docs.extend(parsed)
                    course_docs += len(parsed)
                continue
            suffix = file_path.suffix.lower()
            try:
                if suffix == ".pdf":
                    parsed = parse_pdf(file_path, {**base_meta, "source_file": file_path.name})
                elif suffix == ".pptx":
                    parsed = parse_pptx(file_path, {**base_meta, "source_file": file_path.name})
                elif suffix in (".md", ".txt"):
                    parsed = parse_text_file(file_path, {**base_meta, "source_file": file_path.name})
                else:
                    skipped_files.append(file_path)
                    continue
            except Exception as exc:
                print(f"[warn] Failed to parse {file_path}: {exc}")
                continue

            all_docs.extend(parsed)
            course_docs += len(parsed)

        print(f"  - {course_id}: {course_docs} chunks")

    if skipped_files:
        exts = sorted({p.suffix.lower() or "(no ext)" for p in skipped_files})
        print(f"\n[note] Ignored {len(skipped_files)} unsupported file(s) with extensions: {', '.join(exts)}")

    return all_docs


def doc_fingerprint(content: str, metadata: dict) -> str:
    return (
        f"{metadata.get('course_id', '')}::"
        f"{metadata.get('source_file', '')}::"
        f"{metadata.get('location', '')}::"
        f"{content}"
    )


def doc_id_from_fingerprint(fingerprint: str) -> str:
    return uuid.uuid5(ID_NAMESPACE, fingerprint).hex


def load_existing_fingerprints(client: QdrantClient) -> set[str]:
    existing: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            content = payload.get("page_content", "")
            meta = payload.get("metadata") or {}
            existing.add(doc_fingerprint(content, meta))
        if offset is None:
            break
    return existing


def parse_retry_delay_seconds(error_text: str) -> float | None:
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", error_text)
    if match:
        return float(match.group(1))
    return None


def wait_for_rate_limit(history: deque[tuple[float, int]], batch_len: int) -> None:
    if MAX_ITEMS_PER_MIN <= 0:
        return
    while True:
        now = time.monotonic()
        while history and (now - history[0][0]) >= RATE_WINDOW_SECONDS:
            history.popleft()
        used = sum(count for _, count in history)
        if not history or (used + batch_len) <= MAX_ITEMS_PER_MIN:
            return
        sleep_for = max(1.0, RATE_WINDOW_SECONDS - (now - history[0][0]) + 0.5)
        print(f"  [rate-limit] {used}/{MAX_ITEMS_PER_MIN} chunks sent in last {int(RATE_WINDOW_SECONDS)}s; waiting {sleep_for:.0f}s...")
        time.sleep(sleep_for)


def embed_batch_with_retry(
    embeddings: GoogleGenerativeAIEmbeddings,
    texts: list[str],
    history: deque[tuple[float, int]],
) -> list[list[float]]:
    for attempt in range(1, MAX_RETRIES + 1):
        wait_for_rate_limit(history, len(texts))
        try:
            vectors = embeddings.embed_documents(texts, batch_size=len(texts))
            history.append((time.monotonic(), len(texts)))
            return vectors
        except Exception as exc:
            err_text = str(exc)
            is_rate_limit = "429" in err_text or "RESOURCE_EXHAUSTED" in err_text
            if not is_rate_limit or attempt == MAX_RETRIES:
                raise
            delay = parse_retry_delay_seconds(err_text) or (15.0 * attempt)
            wait_secs = delay + 2.0
            print(
                f"  [retry {attempt}/{MAX_RETRIES}] Hit Gemini rate limit (429); "
                f"sleeping {wait_secs:.0f}s before retrying..."
            )
            time.sleep(wait_secs)
    raise RuntimeError("Unreachable retry loop exit")


def build_index(rebuild: bool = False, fetch_only: bool = False) -> None:
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        registry = json.load(f)

    print("Scanning knowledge_base/ ...")
    all_docs = collect_documents(registry)
    print(f"Prepared {len(all_docs)} total chunks across your NYU courses.")

    if fetch_only:
        print("\n[fetch-only] Finished fetching and caching links without calling the embedding API.")
        return

    if not all_docs:
        print(
            "\nNo supported content found yet.\n"
            f"Drop .pdf/.pptx/.md/.txt files (or links.txt) into subfolders under {KB_DIR}/ and re-run `python ingest.py`."
        )
        return

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            "\nMissing GOOGLE_API_KEY.\n"
            "Copy `.env.example` to `.env`, add your Google AI Studio key, and re-run `python ingest.py`.",
            file=sys.stderr,
        )
        sys.exit(1)
    os.environ.setdefault("GOOGLE_API_KEY", api_key)

    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)

    backend_desc = describe_backend()
    client = get_qdrant_client()
    try:
        if rebuild and client.collection_exists(COLLECTION_NAME):
            print(f"[rebuild] Deleting existing '{COLLECTION_NAME}' collection...")
            client.delete_collection(COLLECTION_NAME)

        collection_exists = client.collection_exists(COLLECTION_NAME)
        existing_fingerprints = load_existing_fingerprints(client) if collection_exists else set()

        # Deduplicate within the scan and skip chunks already stored in Qdrant.
        pending: list[tuple[str, Document]] = []
        seen_in_scan: set[str] = set()
        for doc in all_docs:
            fp = doc_fingerprint(doc.page_content, doc.metadata)
            if fp in seen_in_scan or fp in existing_fingerprints:
                continue
            seen_in_scan.add(fp)
            pending.append((doc_id_from_fingerprint(fp), doc))

        skipped = len(all_docs) - len(pending)
        if skipped:
            print(f"Skipping {skipped} chunk(s) already indexed (or duplicate).")

        if not pending:
            print(f"All chunks are already indexed in {backend_desc} (collection: {COLLECTION_NAME}).")
            return

        effective_batch = max(1, BATCH_SIZE)
        if MAX_ITEMS_PER_MIN > 0:
            effective_batch = min(effective_batch, MAX_ITEMS_PER_MIN)
            est_mins = len(pending) / MAX_ITEMS_PER_MIN
            print(
                f"Embedding {len(pending)} new chunk(s) in batches of {effective_batch} "
                f"(paced at <= {MAX_ITEMS_PER_MIN}/min; ~{est_mins:.1f} min). "
                "Progress is saved after every batch."
            )
        else:
            print(f"Embedding {len(pending)} new chunk(s) in batches of {effective_batch}...")

        history: deque[tuple[float, int]] = deque()
        indexed = 0
        total = len(pending)

        for start in range(0, total, effective_batch):
            batch = pending[start : start + effective_batch]
            texts = [doc.page_content for _, doc in batch]
            vectors = embed_batch_with_retry(embeddings, texts, history)

            if not collection_exists:
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
                )
                ensure_payload_indexes(client, collection_name=COLLECTION_NAME)
                collection_exists = True

            points = [
                models.PointStruct(
                    id=doc_id,
                    vector=vec,
                    payload={"page_content": doc.page_content, "metadata": doc.metadata},
                )
                for (doc_id, doc), vec in zip(batch, vectors)
            ]
            client.upsert(collection_name=COLLECTION_NAME, points=points)
            indexed += len(batch)
            print(f"Indexed {indexed}/{total} new chunks (total in DB: {client.count(COLLECTION_NAME).count})...")

        info = client.get_collection(COLLECTION_NAME)
        print(
            f"\nIndexed successfully into {backend_desc} "
            f"(collection: {COLLECTION_NAME}, points: {info.points_count}, dim: {info.config.params.vectors.size})."
        )
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index NYU coursework into local Qdrant.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete the existing collection and re-embed all chunks from scratch.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Fetch/cache links.txt web articles and YouTube transcripts without calling Gemini embeddings.",
    )
    args = parser.parse_args()
    build_index(rebuild=args.rebuild, fetch_only=args.fetch_only)
