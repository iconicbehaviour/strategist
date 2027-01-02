# NYU Strategist — System Log

## 1. Architecture

```mermaid
flowchart LR
    User(("User Browser"))

    subgraph Vercel["Vercel (Free, no card)"]
        UI["web/ (Next.js UI)<br/>Passcode gate + chat + trace + upload"]
    end

    subgraph Render["Render Free Docker (no card)"]
        API["api.py (FastAPI)<br/>Passcode auth + SSRF check + CORS"]
        Service["rag_service.py<br/>Route + retry + synthesize"]
        Ret["retriever.py<br/>Dense + BM25 (RRF)"]
        Rank["FlashRank (optional)<br/>Local reranker + threshold"]
    end

    subgraph CloudData["Cloud Data & AI (Free, no card)"]
        Pinecone[("Pinecone Starter (2 GB)<br/>3072-dim cosine vectors")]
        Gemini["Gemini API<br/>Embeddings + 3.5 Flash-Lite"]
        WebYT["Web articles + YouTube"]
    end

    subgraph Local["Local Tools (Batch & Eval)"]
        Files[".pdf / .pptx / .md / .txt"]
        Extract["extract_links.py -> links.txt"]
        Ingest["ingest.py (cache + resume)"]
        QdrantLocal[("qdrant_db/ (local)")]
        Push["push_to_cloud.py<br/>Copy vectors (0 API calls)"]
        Eval["eval.py + eval_questions.json"]
    end

    User --> UI
    UI -->|"HTTPS + X-App-Passcode"| API
    API --> Service --> Ret --> Rank
    Ret --> Pinecone
    Service --> Gemini
    API -->|"Upload / URL ingest"| Pinecone
    API --> WebYT
    Files --> Extract --> Ingest --> QdrantLocal
    QdrantLocal --> Push --> Pinecone
    Eval -.-> Ret
```

## 2. Build Log (Step by Step)

1. Created project folder `nyu-strategist/` with 4 course folders inside `knowledge_base/`.
2. Created `courses_registry.json` defining the 4 cognitive lenses.
3. Created `.env.example`, `.gitignore`, `requirements.txt`, and `README.md`.
4. Created Python 3.12 `.venv` and installed core LangChain, Qdrant, PDF, and PPTX packages.
5. Built `ingest.py` to parse `.pdf` and `.pptx` into local Qdrant (`qdrant_db/`).
6. Added Free Tier rate limiting, 429 retry-with-sleep, and resume-by-fingerprint.
7. Indexed `design_strategy` (856 chunks) and `tech_strategy` (97 chunks).
8. Built `strategist.py` for lens routing, retrieval trace, and cited synthesis.
9. Switched chat model from `gemini-2.5-flash` to `gemini-3.5-flash-lite`.
10. Added GenAI PDFs; indexed 25 chunks before hitting daily limit (978 saved; 367 PDF chunks pending).
11. Installed `rank-bm25`, `trafilatura`, `youtube-transcript-api`, and `flashrank`.
12. Built `extract_links.py` to pull clean reading URLs into `links.txt`.
13. Extended `ingest.py` for `.md`, `.txt`, web articles, and YouTube transcripts (`.web_cache/` + `--fetch-only`).
14. Built `retriever.py` with active-course discovery, stopword-filtered BM25 + dense RRF, FlashRank reranking, and thresholds.
15. Updated `strategist.py` to use `retriever.py` and abstain below threshold.
16. Created `eval.py` and `eval_questions.json` (`--offline` tested; `--compare` ready).
17. Created this running `SYSTEM.md` file.
18. Installed `fastapi`, `uvicorn[standard]`, and `python-multipart`.
19. Built `qdrant_store.py` (local `qdrant_db/` or Qdrant Cloud, payload indexes, stale-source deletion).
20. Built `push_to_cloud.py` to copy all local vectors to cloud with zero embedding calls.
21. Extracted shared routing, retry/backoff, abstention, and synthesis logic into `rag_service.py`.
22. Built `api.py` (FastAPI) with passcode auth, CORS, SSRF-safe URL ingest, file upload with stale-chunk replace, source deletion, and `/health`.
23. Removed `QdrantVectorStore` wrapper from `retriever.py` to eliminate a wasted startup `"dummy_text"` embedding call.
24. Added `Dockerfile` and `.dockerignore`.
25. Built `web/` (Next.js 15 + TypeScript + Tailwind) with passcode gate, chat + retrieval trace, and Knowledge Base upload/URL/delete UI.
26. Verified FastAPI tests and full Next.js production build.
27. Initialized clean root Git repo and pushed to `iconicbehaviour/strategist` on GitHub (`main`).
28. Installed `pinecone` (`11.1.0`) and built `vector_store.py` unifying local Qdrant, Qdrant Cloud, and Pinecone Starter (no credit card).
29. Updated `push_to_cloud.py`, `retriever.py`, `api.py`, `ingest.py`, `strategist.py`, `eval.py`, and `Dockerfile` to use `vector_store.py` (plus `DISABLE_RERANKER=1` option for Render Free 512 MB RAM).
30. Updated deployment target in docs from Qdrant Cloud + HF Spaces Docker to Pinecone Starter + Render Free Docker + Vercel (all no credit card).
