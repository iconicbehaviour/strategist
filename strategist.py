import argparse
import sys

from qdrant_store import COLLECTION_NAME, describe_backend, get_qdrant_client
from rag_service import build_embeddings, build_llm, load_registry, run_strategist_query
from retriever import HybridRetriever

DEFAULT_QUESTION = (
    "A mid-sized healthcare company wants to launch an internal GenAI clinical assistant. "
    "How should we frame the problem, validate it with doctors, and ensure it builds a real competitive moat?"
)


def format_scores(scores: dict) -> str:
    parts = []
    for key in ("rerank", "dense", "bm25", "rrf"):
        val = scores.get(key)
        if val is not None:
            parts.append(f"{key}={val:.3f}" if key != "bm25" else f"{key}={val:.2f}")
    return ", ".join(parts) or "n/a"


def ask_strategist(question: str, mode: str = "hybrid_rerank", top_k: int = 3) -> None:
    try:
        full_registry = load_registry()
        llm, chat_model = build_llm()
        embeddings, _ = build_embeddings()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    client = get_qdrant_client()
    try:
        if not client.collection_exists(COLLECTION_NAME):
            print(
                f"Collection '{COLLECTION_NAME}' not found in {describe_backend()}. "
                "Run `python ingest.py` (or `python push_to_cloud.py`) first.",
                file=sys.stderr,
            )
            sys.exit(1)

        retriever = HybridRetriever(client=client, embeddings=embeddings)
        result = run_strategist_query(
            question=question,
            retriever=retriever,
            llm=llm,
            chat_model=chat_model,
            full_registry=full_registry,
            mode=mode,
            top_k=top_k,
        )

        print(f"Backend: {describe_backend()}")
        print(
            "Active courses: "
            + (", ".join(f"{k} ({v})" for k, v in result.active_courses.items()) or "none")
        )
        if result.skipped_empty_courses:
            print(f"Skipped empty courses: {', '.join(result.skipped_empty_courses)}")
        print(f"Retrieval mode: {result.mode} | top_k={result.top_k} | latency={result.latency_ms}ms")

        print("\n--- RETRIEVAL TRACE ---")
        if result.abstain_reason == "router_out_of_domain":
            print("Router determined this question is outside your indexed coursework.")
        else:
            by_lens: dict[str, list[dict]] = {}
            for row in result.trace:
                by_lens.setdefault(row["course_id"], []).append(row)
            for lens in result.selected_lenses:
                cid = lens["course_id"]
                print(f"\n[Lens: {cid}] Sub-query: '{lens['sub_query']}'")
                rows = by_lens.get(cid, [])
                if not rows:
                    print("  -> No matching chunks found.")
                for row in rows:
                    flag = "OK" if row["passed_threshold"] else "BELOW THRESHOLD"
                    print(f"  -> [{flag}] {format_scores(row['scores'])} | {row['citation']}")

        print("\n--- STRATEGIST RESPONSE ---\n")
        print(result.answer)
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query your 4-lens NYU Strategist RAG.")
    parser.add_argument(
        "--mode",
        choices=["dense", "hybrid", "hybrid_rerank"],
        default="hybrid_rerank",
        help="Retrieval pipeline mode (default: hybrid_rerank).",
    )
    parser.add_argument("--k", type=int, default=3, help="Final chunks kept per lens (default: 3).")
    parser.add_argument("question", nargs="*", help="Strategic question to ask.")
    args = parser.parse_args()

    user_question = " ".join(args.question).strip() or DEFAULT_QUESTION
    ask_strategist(user_question, mode=args.mode, top_k=args.k)
