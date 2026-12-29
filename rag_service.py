import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field

from retriever import HybridRetriever, RetrievedChunk

PROJECT_ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = PROJECT_ROOT / "courses_registry.json"

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


class LensQuery(BaseModel):
    course_id: str = Field(description="Must match a key in the available lenses JSON")
    sub_query: str = Field(description="Targeted search query tailored to this course's frameworks")


class RouterPlan(BaseModel):
    selected_lenses: list[LensQuery] = Field(
        description="1 to 3 most relevant available courses (use empty list if the question is completely outside all listed courses)"
    )


@dataclass
class StrategistResult:
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None
    mode: str
    top_k: int
    chat_model: str
    active_courses: dict[str, int]
    skipped_empty_courses: list[str]
    selected_lenses: list[dict[str, str]]
    trace: list[dict[str, Any]]
    latency_ms: int


def load_registry() -> dict[str, Any]:
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        return json.load(f)


def ensure_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing GOOGLE_API_KEY. Set it in `.env` (or environment variables)."
        )
    os.environ.setdefault("GOOGLE_API_KEY", api_key)
    return api_key


def build_llm() -> tuple[ChatGoogleGenerativeAI, str]:
    ensure_api_key()
    chat_model = os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    return ChatGoogleGenerativeAI(model=chat_model), chat_model


def build_embeddings() -> tuple[GoogleGenerativeAIEmbeddings, str]:
    ensure_api_key()
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return GoogleGenerativeAIEmbeddings(model=embedding_model), embedding_model


def _parse_retry_delay(error_text: str) -> float | None:
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def invoke_with_retry(fn, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            retryable = any(code in msg for code in ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if not retryable or attempt == max_retries:
                raise
            delay = _parse_retry_delay(msg) or (2.0 * attempt)
            time.sleep(min(delay + 1.0, 20.0))
    raise RuntimeError("Unreachable retry state")


def serialize_chunk(course_id: str, sub_query: str, chunk: RetrievedChunk) -> dict[str, Any]:
    m = chunk.doc.metadata
    return {
        "course_id": course_id,
        "course_name": m.get("course_name", course_id),
        "sub_query": sub_query,
        "source_file": m.get("source_file", "Unknown"),
        "location": m.get("location", "N/A"),
        "format": m.get("format", "unknown"),
        "url": m.get("url"),
        "citation": chunk.citation,
        "passed_threshold": chunk.passed_threshold,
        "scores": {
            "rerank": round(chunk.rerank_score, 4) if chunk.rerank_score is not None else None,
            "dense": round(chunk.dense_score, 4) if chunk.dense_score is not None else None,
            "bm25": round(chunk.bm25_score, 4) if chunk.bm25_score is not None else None,
            "rrf": round(chunk.rrf_score, 4) if chunk.rrf_score is not None else None,
        },
        "excerpt": chunk.doc.page_content[:350],
    }


def run_strategist_query(
    question: str,
    retriever: HybridRetriever,
    llm: ChatGoogleGenerativeAI,
    chat_model: str,
    full_registry: dict[str, Any],
    *,
    mode: str = "hybrid_rerank",
    top_k: int = 3,
) -> StrategistResult:
    t0 = time.perf_counter()
    counts = retriever.course_counts()
    active_registry = {
        cid: info for cid, info in full_registry.items() if cid in retriever.populated_courses
    }
    active_counts = {cid: counts[cid] for cid in active_registry}
    empty_courses = [cid for cid in full_registry if cid not in active_registry]

    if not active_registry:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return StrategistResult(
            question=question,
            answer="No coursework is indexed yet. Upload a PDF/PPTX/MD file or run `python ingest.py` first.",
            abstained=True,
            abstain_reason="empty_index",
            mode=mode,
            top_k=top_k,
            chat_model=chat_model,
            active_courses=active_counts,
            skipped_empty_courses=empty_courses,
            selected_lenses=[],
            trace=[],
            latency_ms=elapsed,
        )

    # 1. Route & decompose question across populated courses only.
    router_prompt = f"""You are a strategic router. Given the user's problem and the AVAILABLE cognitive lenses below, pick 1-3 lenses and write a targeted search query for each.
If the question is clearly outside ALL listed business/design/technology strategy courses (for example, unrelated coding syntax, recipes, or trivia), return an empty `selected_lenses` list.

Available Lenses:
{json.dumps(active_registry, indent=2)}

User Question: {question}"""

    structured_llm = llm.with_structured_output(RouterPlan)
    plan: RouterPlan = invoke_with_retry(lambda: structured_llm.invoke(router_prompt))

    if not plan.selected_lenses:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return StrategistResult(
            question=question,
            answer=(
                "I'm abstaining from answering using your NYU coursework: this question doesn't match "
                "any of the currently indexed courses (" + ", ".join(active_registry.keys()) + ")."
            ),
            abstained=True,
            abstain_reason="router_out_of_domain",
            mode=mode,
            top_k=top_k,
            chat_model=chat_model,
            active_courses=active_counts,
            skipped_empty_courses=empty_courses,
            selected_lenses=[],
            trace=[],
            latency_ms=elapsed,
        )

    # 2. Retrieve filtered chunks per lens with hybrid search + reranking.
    retrieved_blocks: list[str] = []
    trace_items: list[dict[str, Any]] = []
    selected_lenses_out: list[dict[str, str]] = []

    for item in plan.selected_lenses:
        if item.course_id not in active_registry:
            continue
        selected_lenses_out.append({"course_id": item.course_id, "sub_query": item.sub_query})
        results = invoke_with_retry(
            lambda cid=item.course_id, sq=item.sub_query: retriever.retrieve(
                sq, cid, mode=mode, top_k=top_k, candidate_k=8
            )
        )
        for chunk in results:
            trace_items.append(serialize_chunk(item.course_id, item.sub_query, chunk))
            if chunk.passed_threshold:
                retrieved_blocks.append(f"[{chunk.citation}]\n{chunk.doc.page_content}")

    if not retrieved_blocks:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return StrategistResult(
            question=question,
            answer=(
                "I don't have strongly relevant evidence in your currently indexed coursework to answer "
                "this question without guessing. Try rephrasing the question, indexing more course "
                "materials, or lowering MIN_DENSE_SCORE / MIN_RERANK_SCORE."
            ),
            abstained=True,
            abstain_reason="below_threshold",
            mode=mode,
            top_k=top_k,
            chat_model=chat_model,
            active_courses=active_counts,
            skipped_empty_courses=empty_courses,
            selected_lenses=selected_lenses_out,
            trace=trace_items,
            latency_ms=elapsed,
        )

    # 3. Synthesize grounded answer with exact citations.
    context = "\n\n---\n\n".join(retrieved_blocks)
    final_prompt = f"""You are a Technology Strategist trained on the user's NYU coursework.
Analyze the question using ONLY the retrieved course frameworks below. Structure your response by cognitive lens, highlight strategic tensions between them, and cite exact sources (Course, File, Slide/Page or Timestamp). If the retrieved passages only partially address the question, say so explicitly rather than inventing citations.

Retrieved Frameworks:
{context}

Question: {question}"""

    answer_msg = invoke_with_retry(lambda: llm.invoke(final_prompt))
    answer_text = answer_msg.content if isinstance(answer_msg.content, str) else str(answer_msg.content)
    elapsed = int((time.perf_counter() - t0) * 1000)

    return StrategistResult(
        question=question,
        answer=answer_text,
        abstained=False,
        abstain_reason=None,
        mode=mode,
        top_k=top_k,
        chat_model=chat_model,
        active_courses=active_counts,
        skipped_empty_courses=empty_courses,
        selected_lenses=selected_lenses_out,
        trace=trace_items,
        latency_ms=elapsed,
    )
