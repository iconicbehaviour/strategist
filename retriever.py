import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_CACHE_DIR = PROJECT_ROOT / ".models_cache"
RRF_K = 60

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "my", "of", "on", "or", "our",
    "that", "the", "this", "to", "we", "what", "when", "where", "which",
    "who", "why", "with", "you", "your",
})


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def doc_key(doc: Document) -> str:
    m = doc.metadata
    return f"{m.get('course_id', '')}::{m.get('source_file', '')}::{m.get('location', '')}::{doc.page_content[:120]}"


@dataclass
class RetrievedChunk:
    doc: Document
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    passed_threshold: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        m = self.doc.metadata
        return f"{m.get('course_name', m.get('course_id', 'Unknown'))} | {m.get('source_file', 'Unknown')} ({m.get('location', 'N/A')})"


class HybridRetriever:
    """Per-course dense (Pinecone or Qdrant) + BM25 hybrid retriever with RRF and optional FlashRank reranking."""

    def __init__(
        self,
        store,
        embeddings=None,
        reranker_model: str | None = None,
        min_dense_score: float | None = None,
        min_rerank_score: float | None = None,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.min_dense_score = (
            min_dense_score
            if min_dense_score is not None
            else float(os.getenv("MIN_DENSE_SCORE", "0.45"))
        )
        self.min_rerank_score = (
            min_rerank_score
            if min_rerank_score is not None
            else float(os.getenv("MIN_RERANK_SCORE", "0.15"))
        )
        self.reranker_model = reranker_model or os.getenv("RERANKER_MODEL", "ms-marco-TinyBERT-L-2-v2")
        self.reranker_disabled = os.getenv("DISABLE_RERANKER", "").strip().lower() in ("1", "true", "yes")
        self._ranker = None
        self._ranker_failed = False

        # Load all payloads once for populated-course discovery and BM25.
        self.docs_by_course: dict[str, list[Document]] = {}
        self.bm25_by_course: dict[str, BM25Okapi] = {}
        self._load_local_corpus()

    def _load_local_corpus(self) -> None:
        self.docs_by_course = {}
        self.bm25_by_course = {}
        for doc in self.store.scroll_documents():
            cid = doc.metadata.get("course_id")
            if not cid:
                continue
            self.docs_by_course.setdefault(cid, []).append(doc)

        for cid, docs in self.docs_by_course.items():
            corpus_tokens = [tokenize(d.page_content) for d in docs]
            self.bm25_by_course[cid] = BM25Okapi(corpus_tokens)

    def reload(self) -> None:
        """Refresh in-memory BM25 index and populated course set after ingest/delete."""
        self._load_local_corpus()

    @property
    def populated_courses(self) -> set[str]:
        return set(self.docs_by_course.keys())

    def course_counts(self) -> dict[str, int]:
        return {cid: len(docs) for cid, docs in sorted(self.docs_by_course.items())}

    def _get_ranker(self):
        if self.reranker_disabled or self._ranker is not None or self._ranker_failed:
            return self._ranker
        try:
            from flashrank import Ranker

            MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(
                model_name=self.reranker_model,
                cache_dir=str(MODELS_CACHE_DIR),
                log_level="ERROR",
            )
        except Exception as exc:
            print(f"[warn] FlashRank reranker unavailable ({exc}); falling back to RRF ordering.")
            self._ranker_failed = True
        return self._ranker

    def _dense_search(self, query: str, course_id: str, k: int) -> list[tuple[Document, float]]:
        if self.embeddings is None:
            raise RuntimeError("Embeddings required for dense/hybrid search.")
        query_vec = self.embeddings.embed_query(query)
        return self.store.query(vector=query_vec, course_id=course_id, limit=k)

    def _bm25_search(self, query: str, course_id: str, k: int) -> list[tuple[Document, float]]:
        docs = self.docs_by_course.get(course_id)
        bm25 = self.bm25_by_course.get(course_id)
        if not docs or bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = bm25.get_scores(q_tokens)
        ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
        out: list[tuple[Document, float]] = []
        for idx, score in ranked[:k]:
            if score > 0:
                out.append((docs[idx], float(score)))
        return out

    def retrieve(
        self,
        query: str,
        course_id: str,
        *,
        mode: str = "hybrid_rerank",
        top_k: int = 3,
        candidate_k: int = 8,
    ) -> list[RetrievedChunk]:
        if course_id not in self.docs_by_course:
            return []

        if mode == "bm25":
            hits = self._bm25_search(query, course_id, k=top_k)
            return [
                RetrievedChunk(doc=d, bm25_score=s, passed_threshold=(s > 0))
                for d, s in hits
            ]

        if mode == "dense":
            hits = self._dense_search(query, course_id, k=top_k)
            return [
                RetrievedChunk(doc=d, dense_score=float(s), passed_threshold=(float(s) >= self.min_dense_score))
                for d, s in hits
            ]

        # Hybrid: Dense + BM25 fused via Reciprocal Rank Fusion (RRF)
        dense_hits = self._dense_search(query, course_id, k=candidate_k)
        bm25_hits = self._bm25_search(query, course_id, k=candidate_k)

        merged: dict[str, RetrievedChunk] = {}
        for rank, (doc, score) in enumerate(dense_hits, start=1):
            key = doc_key(doc)
            chunk = merged.setdefault(key, RetrievedChunk(doc=doc, rrf_score=0.0))
            chunk.dense_score = float(score)
            chunk.rrf_score = (chunk.rrf_score or 0.0) + 1.0 / (RRF_K + rank)

        for rank, (doc, score) in enumerate(bm25_hits, start=1):
            key = doc_key(doc)
            chunk = merged.setdefault(key, RetrievedChunk(doc=doc, rrf_score=0.0))
            chunk.bm25_score = float(score)
            chunk.rrf_score = (chunk.rrf_score or 0.0) + 1.0 / (RRF_K + rank)

        candidates = sorted(merged.values(), key=lambda c: c.rrf_score or 0.0, reverse=True)[:candidate_k]

        if mode == "hybrid" or not candidates:
            selected = candidates[:top_k]
            for c in selected:
                c.passed_threshold = c.dense_score is not None and c.dense_score >= self.min_dense_score
            return selected

        # hybrid_rerank: cross-encoder rerank via local FlashRank (skipped if DISABLE_RERANKER=1)
        ranker = self._get_ranker()
        if ranker is None:
            selected = candidates[:top_k]
            for c in selected:
                c.passed_threshold = c.dense_score is not None and c.dense_score >= self.min_dense_score
            return selected

        from flashrank import RerankRequest

        passages = [{"id": i, "text": c.doc.page_content[:2000]} for i, c in enumerate(candidates)]
        reranked = ranker.rerank(RerankRequest(query=query, passages=passages))
        out: list[RetrievedChunk] = []
        for item in reranked[:top_k]:
            chunk = candidates[item["id"]]
            chunk.rerank_score = float(item["score"])
            rerank_ok = chunk.rerank_score >= self.min_rerank_score
            if chunk.dense_score is not None:
                chunk.passed_threshold = (chunk.dense_score >= self.min_dense_score) and rerank_ok
            else:
                chunk.passed_threshold = chunk.rerank_score >= max(0.5, self.min_rerank_score)
            out.append(chunk)
        return out
