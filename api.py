import hmac
import ipaddress
import os
import socket
import tempfile
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from qdrant_client import models

import ingest
from qdrant_store import COLLECTION_NAME, delete_source_points, describe_backend, ensure_collection, get_qdrant_client
from rag_service import build_embeddings, build_llm, load_registry, run_strategist_query
from retriever import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

ALLOWED_EXTENSIONS = {".pdf", ".pptx", ".md", ".txt"}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


class AppState:
    client = None
    retriever: HybridRetriever | None = None
    llm = None
    embeddings = None
    chat_model: str = ""
    embedding_model: str = ""
    registry: dict = {}


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.registry = load_registry()
    state.client = get_qdrant_client()
    try:
        state.llm, state.chat_model = build_llm()
        state.embeddings, state.embedding_model = build_embeddings()
    except RuntimeError as exc:
        # Allow /health to respond even if API key is missing during container smoke tests.
        print(f"[warn] {exc}")
        state.llm = None
        state.embeddings = None

    state.retriever = HybridRetriever(
        client=state.client,
        embeddings=state.embeddings,
        collection_name=COLLECTION_NAME,
    )
    print(f"[startup] Backend: {describe_backend()} | Courses: {state.retriever.course_counts()}")
    if not os.getenv("APP_PASSCODE", "").strip():
        print("[warn] APP_PASSCODE is unset — API endpoints are open (fine for local dev, set it in production!).")
    try:
        yield
    finally:
        if state.client is not None:
            state.client.close()


app = FastAPI(title="NYU Strategist API", version="1.0.0", lifespan=lifespan)

raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def require_passcode(x_app_passcode: str | None = Header(default=None)) -> None:
    expected = os.getenv("APP_PASSCODE", "").strip()
    if not expected:
        return
    if not x_app_passcode or not hmac.compare_digest(x_app_passcode, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing passcode.")


def validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Only valid http:// or https:// URLs are allowed.")
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        raise HTTPException(status_code=400, detail="Private/local URLs are not allowed.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise HTTPException(status_code=400, detail=f"Could not resolve hostname: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise HTTPException(status_code=400, detail="URL resolves to a non-public IP address.")


def _upsert_documents(docs: list, course_id: str, replace_existing: bool) -> int:
    if not docs:
        return 0
    if state.embeddings is None:
        raise HTTPException(status_code=503, detail="GOOGLE_API_KEY is not configured on the server.")
    if state.client is None or state.retriever is None:
        raise HTTPException(status_code=503, detail="Vector store is not initialized.")

    if replace_existing:
        sources = {d.metadata.get("source_file") for d in docs if d.metadata.get("source_file")}
        for src in sources:
            delete_source_points(state.client, course_id=course_id, source_file=src, collection_name=COLLECTION_NAME)

    existing_fps = (
        ingest.load_existing_fingerprints(state.client)
        if state.client.collection_exists(COLLECTION_NAME)
        else set()
    )
    pending = []
    seen = set()
    for doc in docs:
        fp = ingest.doc_fingerprint(doc.page_content, doc.metadata)
        if fp in seen or fp in existing_fps:
            continue
        seen.add(fp)
        pending.append((ingest.doc_id_from_fingerprint(fp), doc))

    if not pending:
        return 0

    batch_size = max(1, min(ingest.BATCH_SIZE, ingest.MAX_ITEMS_PER_MIN or ingest.BATCH_SIZE))
    history: deque[tuple[float, int]] = deque()
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        texts = [doc.page_content for _, doc in batch]
        try:
            vectors = ingest.embed_batch_with_retry(state.embeddings, texts, history)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Embedding failed: {exc}") from exc
        ensure_collection(state.client, vector_size=len(vectors[0]), collection_name=COLLECTION_NAME)
        points = [
            models.PointStruct(
                id=doc_id,
                vector=vec,
                payload={"page_content": doc.page_content, "metadata": doc.metadata},
            )
            for (doc_id, doc), vec in zip(batch, vectors)
        ]
        state.client.upsert(collection_name=COLLECTION_NAME, points=points)

    state.retriever.reload()
    return len(pending)


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    mode: Literal["dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=3, ge=1, le=8)


class UrlIngestRequest(BaseModel):
    course_id: str
    url: str = Field(min_length=8, max_length=2000)
    replace_existing: bool = True


class DeleteSourceRequest(BaseModel):
    course_id: str
    source_file: str


@app.get("/health")
def health():
    counts = state.retriever.course_counts() if state.retriever else {}
    return {
        "status": "ok",
        "backend": describe_backend(),
        "total_chunks": sum(counts.values()),
        "courses": counts,
        "auth_enabled": bool(os.getenv("APP_PASSCODE", "").strip()),
        "chat_model": state.chat_model or None,
    }


@app.get("/courses", dependencies=[Depends(require_passcode)])
def list_courses():
    counts = state.retriever.course_counts() if state.retriever else {}
    sources_by_course: dict[str, list[dict]] = {}
    if state.retriever:
        for cid, docs in state.retriever.docs_by_course.items():
            by_src: dict[str, dict] = {}
            for d in docs:
                src = d.metadata.get("source_file", "Unknown")
                entry = by_src.setdefault(
                    src,
                    {"source_file": src, "format": d.metadata.get("format", "unknown"), "chunks": 0, "url": d.metadata.get("url")},
                )
                entry["chunks"] += 1
            sources_by_course[cid] = sorted(by_src.values(), key=lambda x: x["source_file"].lower())

    items = []
    for cid, info in state.registry.items():
        items.append(
            {
                "course_id": cid,
                "course_name": info["course_name"],
                "cognitive_lens": info["cognitive_lens"],
                "thinking_modes": info["thinking_modes"],
                "chunk_count": counts.get(cid, 0),
                "sources": sources_by_course.get(cid, []),
            }
        )
    return {"courses": items, "total_chunks": sum(counts.values())}


@app.post("/query", dependencies=[Depends(require_passcode)])
def query_strategist(req: QueryRequest):
    if state.llm is None or state.embeddings is None:
        raise HTTPException(status_code=503, detail="GOOGLE_API_KEY is not configured on the server.")
    if state.retriever is None:
        raise HTTPException(status_code=503, detail="Retriever is not initialized.")

    try:
        result = run_strategist_query(
            question=req.question.strip(),
            retriever=state.retriever,
            llm=state.llm,
            chat_model=state.chat_model,
            full_registry=state.registry,
            mode=req.mode,
            top_k=req.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query failed: {exc}") from exc

    return {
        "question": result.question,
        "answer": result.answer,
        "abstained": result.abstained,
        "abstain_reason": result.abstain_reason,
        "mode": result.mode,
        "top_k": result.top_k,
        "chat_model": result.chat_model,
        "active_courses": result.active_courses,
        "skipped_empty_courses": result.skipped_empty_courses,
        "selected_lenses": result.selected_lenses,
        "trace": result.trace,
        "latency_ms": result.latency_ms,
    }


@app.post("/ingest/file", dependencies=[Depends(require_passcode)])
async def ingest_file(
    course_id: str = Form(...),
    replace_existing: bool = Form(True),
    file: UploadFile = File(...),
):
    if course_id not in state.registry:
        raise HTTPException(status_code=400, detail=f"Unknown course_id '{course_id}'.")

    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit.")

    info = state.registry[course_id]
    base_meta = {
        "course_id": course_id,
        "course_name": info["course_name"],
        "cognitive_lens": info["cognitive_lens"],
        "thinking_modes": info["thinking_modes"],
        "tier": "foundational",
        "source_file": filename,
    }

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        tmp_path = Path(tmp.name)
        try:
            if suffix == ".pdf":
                docs = ingest.parse_pdf(tmp_path, base_meta)
            elif suffix == ".pptx":
                docs = ingest.parse_pptx(tmp_path, base_meta)
            else:
                docs = ingest.parse_text_file(tmp_path, base_meta)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse {filename}: {exc}") from exc

    if not docs:
        raise HTTPException(status_code=400, detail=f"No readable text found in {filename}.")

    added = _upsert_documents(docs, course_id=course_id, replace_existing=replace_existing)
    return {
        "course_id": course_id,
        "source_file": filename,
        "parsed_chunks": len(docs),
        "added_chunks": added,
        "total_course_chunks": state.retriever.course_counts().get(course_id, 0) if state.retriever else 0,
    }


@app.post("/ingest/url", dependencies=[Depends(require_passcode)])
def ingest_url(req: UrlIngestRequest):
    if req.course_id not in state.registry:
        raise HTTPException(status_code=400, detail=f"Unknown course_id '{req.course_id}'.")

    url = req.url.strip()
    validate_public_url(url)

    info = state.registry[req.course_id]
    base_meta = {
        "course_id": req.course_id,
        "course_name": info["course_name"],
        "cognitive_lens": info["cognitive_lens"],
        "thinking_modes": info["thinking_modes"],
        "tier": "foundational",
    }

    yt_id = ingest.extract_youtube_id(url)
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_dir = Path(tmp_dir)
        try:
            if yt_id:
                docs = ingest.parse_youtube_url(url, yt_id, cache_dir, base_meta)
            else:
                docs = ingest.parse_web_url(url, cache_dir, base_meta)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed fetching URL: {exc}") from exc

    if not docs:
        raise HTTPException(status_code=400, detail="No usable text/transcript found at that URL.")

    source_file = docs[0].metadata.get("source_file", url)
    added = _upsert_documents(docs, course_id=req.course_id, replace_existing=req.replace_existing)
    return {
        "course_id": req.course_id,
        "source_file": source_file,
        "format": docs[0].metadata.get("format", "web"),
        "parsed_chunks": len(docs),
        "added_chunks": added,
        "total_course_chunks": state.retriever.course_counts().get(req.course_id, 0) if state.retriever else 0,
    }


@app.delete("/sources", dependencies=[Depends(require_passcode)])
def remove_source(req: DeleteSourceRequest):
    if req.course_id not in state.registry:
        raise HTTPException(status_code=400, detail=f"Unknown course_id '{req.course_id}'.")
    if state.client is None or state.retriever is None:
        raise HTTPException(status_code=503, detail="Vector store is not initialized.")
    delete_source_points(state.client, course_id=req.course_id, source_file=req.source_file, collection_name=COLLECTION_NAME)
    state.retriever.reload()
    return {
        "deleted": True,
        "course_id": req.course_id,
        "source_file": req.source_file,
        "total_course_chunks": state.retriever.course_counts().get(req.course_id, 0),
    }
