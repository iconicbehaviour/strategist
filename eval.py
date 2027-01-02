import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from retriever import HybridRetriever
from vector_store import get_vector_store

PROJECT_ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = PROJECT_ROOT / "courses_registry.json"
DEFAULT_EVAL_FILE = PROJECT_ROOT / "eval_questions.json"

load_dotenv(PROJECT_ROOT / ".env")


def evaluate_mode(
    retriever: HybridRetriever,
    cases: list[dict],
    mode: str,
    top_k: int,
    use_router: bool = False,
    llm=None,
    active_registry: dict | None = None,
) -> dict:
    from pydantic import BaseModel, Field

    class LensQuery(BaseModel):
        course_id: str = Field(description="Must match a key in available lenses")
        sub_query: str = Field(description="Targeted search query")

    class RouterPlan(BaseModel):
        selected_lenses: list[LensQuery]

    in_domain_total = 0
    source_hits = 0
    keyword_hits = 0
    mrr_sum = 0.0
    router_hits = 0
    router_total = 0

    ood_total = 0
    ood_abstained = 0

    print(f"\n=== EVAL MODE: {mode} (top_k={top_k}, router={'on' if use_router else 'oracle'}) ===")
    for case in cases:
        cid = case["id"]
        question = case["question"]
        should_abstain = bool(case.get("should_abstain", False))
        expected_courses = case.get("expected_courses", [])
        expected_sources = [s.lower() for s in case.get("expected_source_substrings", [])]
        expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]

        # Optionally skip cases waiting for more chunks to be indexed.
        min_chunks = case.get("min_course_chunks", 0)
        if not should_abstain and min_chunks > 0:
            counts = retriever.course_counts()
            if any(counts.get(ec, 0) < min_chunks for ec in expected_courses):
                print(f"  [skip] {cid} (course not yet indexed past {min_chunks} chunks)")
                continue

        if use_router and llm is not None and active_registry is not None:
            router_prompt = (
                "Pick 1-3 relevant courses from the JSON below and write a sub-query for each. "
                "Return an empty list if the question is outside all listed courses.\n\n"
                f"Available Lenses:\n{json.dumps(active_registry, indent=2)}\n\nQuestion: {question}"
            )
            plan: RouterPlan = llm.with_structured_output(RouterPlan).invoke(router_prompt)
            lens_queries = [
                (lq.course_id, lq.sub_query)
                for lq in plan.selected_lenses
                if lq.course_id in retriever.populated_courses
            ]
        else:
            # Oracle routing for isolating retrieval & abstention quality (0 LLM calls).
            target_courses = expected_courses if expected_courses else sorted(retriever.populated_courses)
            lens_queries = [
                (ec, question) for ec in target_courses if ec in retriever.populated_courses
            ]

        all_chunks = []
        for course_id, sub_q in lens_queries:
            all_chunks.extend(
                retriever.retrieve(sub_q, course_id, mode=mode, top_k=top_k, candidate_k=8)
            )

        passing = [c for c in all_chunks if c.passed_threshold]
        abstained = len(passing) == 0

        if should_abstain:
            ood_total += 1
            if abstained:
                ood_abstained += 1
                print(f"  [PASS abstain] {cid}")
            else:
                top_src = passing[0].citation if passing else "n/a"
                print(f"  [FAIL abstain] {cid} -> returned {len(passing)} chunk(s), top: {top_src}")
            continue

        in_domain_total += 1
        if use_router:
            router_total += 1
            chosen = {c for c, _ in lens_queries}
            if set(expected_courses).issubset(chosen):
                router_hits += 1

        # Compute source hit & MRR over returned passing chunks (ordered best-first per mode).
        ranked_pool = passing if passing else all_chunks
        first_rank = None
        for rank, chunk in enumerate(ranked_pool, start=1):
            src_low = chunk.doc.metadata.get("source_file", "").lower()
            if expected_sources and any(sub in src_low for sub in expected_sources):
                first_rank = rank
                break

        hit_src = (first_rank is not None) if expected_sources else (len(passing) > 0)
        if hit_src:
            source_hits += 1
            mrr_sum += (1.0 / first_rank) if first_rank else 1.0

        combined_text = " ".join(c.doc.page_content.lower() for c in passing)
        hit_kw = all(kw in combined_text for kw in expected_keywords) if expected_keywords else True
        if hit_kw:
            keyword_hits += 1

        status = "PASS" if (hit_src and hit_kw and not abstained) else "PARTIAL/FAIL"
        top_info = passing[0].citation if passing else "ABSTAINED"
        print(
            f"  [{status}] {cid} | src_hit={hit_src} kw_hit={hit_kw} "
            f"mrr={(1.0/first_rank if first_rank else 0.0):.2f} | top: {top_info}"
        )

    summary = {
        "mode": mode,
        "source_hit_rate": source_hits / in_domain_total if in_domain_total else 0.0,
        "keyword_hit_rate": keyword_hits / in_domain_total if in_domain_total else 0.0,
        "mrr": mrr_sum / in_domain_total if in_domain_total else 0.0,
        "abstention_acc": ood_abstained / ood_total if ood_total else 0.0,
        "in_domain_n": in_domain_total,
        "ood_n": ood_total,
    }
    if use_router and router_total:
        summary["router_hit_rate"] = router_hits / router_total

    print(
        f"Summary ({mode}): "
        f"src_hit={summary['source_hit_rate']:.0%} ({source_hits}/{in_domain_total}), "
        f"kw_hit={summary['keyword_hit_rate']:.0%} ({keyword_hits}/{in_domain_total}), "
        f"MRR={summary['mrr']:.2f}, "
        f"abstain={summary['abstention_acc']:.0%} ({ood_abstained}/{ood_total})"
        + (f", router={summary['router_hit_rate']:.0%}" if "router_hit_rate" in summary else "")
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NYU Strategist retrieval & abstention.")
    parser.add_argument("--eval-file", default=str(DEFAULT_EVAL_FILE))
    parser.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid", "hybrid_rerank"],
        default="hybrid_rerank",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run dense, hybrid, and hybrid_rerank side-by-side.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run BM25-only eval with zero Gemini API calls.",
    )
    parser.add_argument(
        "--use-router",
        action="store_true",
        help="Also test Gemini routing (uses chat API quota).",
    )
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    with open(args.eval_file, encoding="utf-8") as f:
        cases = json.load(f)
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        full_registry = json.load(f)

    modes = ["bm25"] if args.offline else (["dense", "hybrid", "hybrid_rerank"] if args.compare else [args.mode])
    needs_embeddings = any(m != "bm25" for m in modes)

    embeddings = None
    llm = None
    if needs_embeddings or args.use_router:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("Missing GOOGLE_API_KEY (use --offline for zero-API BM25 check).", file=sys.stderr)
            sys.exit(1)
        os.environ.setdefault("GOOGLE_API_KEY", api_key)
        if needs_embeddings:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            embeddings = GoogleGenerativeAIEmbeddings(
                model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
            )
        if args.use_router:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"))

    store = get_vector_store()
    try:
        retriever = HybridRetriever(store=store, embeddings=embeddings)
        print("Backend:", store.describe())
        print("Indexed chunks:", retriever.course_counts())
        active_registry = {
            cid: info for cid, info in full_registry.items() if cid in retriever.populated_courses
        }
        summaries = [
            evaluate_mode(
                retriever,
                cases,
                mode=m,
                top_k=args.k,
                use_router=args.use_router,
                llm=llm,
                active_registry=active_registry,
            )
            for m in modes
        ]
        if len(summaries) > 1:
            print("\n=== SIDE-BY-SIDE COMPARISON ===")
            print(f"{'mode':<16} {'src_hit':>8} {'kw_hit':>8} {'MRR':>6} {'abstain':>8}")
            for s in summaries:
                print(
                    f"{s['mode']:<16} {s['source_hit_rate']:>7.0%} {s['keyword_hit_rate']:>7.0%} "
                    f"{s['mrr']:>6.2f} {s['abstention_acc']:>7.0%}"
                )
    finally:
        store.close()


if __name__ == "__main__":
    main()
