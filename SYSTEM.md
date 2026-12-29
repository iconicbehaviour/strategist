# NYU Strategist — System Log

## 1. Architecture

```mermaid
flowchart LR
    User(("User Browser"))

    subgraph Vercel["Vercel (Free Tier)"]
        UI["web/ (Next.js UI)<br/>Passcode gate + chat + trace + upload"]
    end

    subgraph HFSpace["Hugging Face Spaces Docker (Free Tier)"]
        API["api.py (FastAPI)<br/>Auth + SSRF check + CORS"]
        Service["rag_service.py<br/>Route + retry + synthesize"]
        Ret["retriever.py<br/>Dense + BM25 (RRF)"]
        Rank["FlashRank (.models_cache/)<br/>Local reranker + threshold"]
    end

    subgraph CloudData["Cloud Data & AI (Free Tier)"]
        Qdrant[("Qdrant Cloud<br/>Vectors + payload indexes")]
        Gemini["Gemini API<br/>Embeddings + 3.5 Flash-Lite"]
        WebYT["Web articles + YouTube"]
    end

    subgraph Local["Local Tools (Batch & Eval)"]
        Files[".pdf / .pptx / .md / .txt"]
        Extract["extract_links.py -> links.txt"]
        Ingest["ingest.py (cache + resume)"]
        Push["push_to_cloud.py<br/>Copy vectors (0 API calls)"]
        Eval["eval.py + eval_questions.json"]
    end

    User --> UI
    UI -->|"HTTPS + X-App-Passcode"| API
    API --> Service --> Ret --> Rank
    Ret --> Qdrant
    Service --> Gemini
    API -->|"Upload / URL ingest"| Qdrant
    API --> WebYT
    Files --> Extract --> Ingest
    Ingest --> Push --> Qdrant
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
19. Built `qdrant_store.py` (auto-switches between local `qdrant_db/` and Qdrant Cloud via `QDRANT_URL`, adds payload indexes, deletes stale sources).
20. Built `push_to_cloud.py` to copy all local vectors to Qdrant Cloud with zero embedding calls.
21. Extracted shared routing, retry/backoff, abstention, and synthesis logic into `rag_service.py` (used by both `strategist.py` and `api.py`).
22. Built `api.py` (FastAPI) with passcode auth, CORS, SSRF-safe URL ingest, file upload with stale-chunk replace, source deletion, and `/health`.
23. Removed `QdrantVectorStore` wrapper from `retriever.py` — calls `client.query_points` directly to eliminate a wasted startup `"dummy_text"` embedding call.
24. Added `Dockerfile` and `.dockerignore` for Hugging Face Spaces Docker (port 7860).
25. Built `web/` (Next.js 15 + TypeScript + Tailwind) with passcode gate, chat + retrieval trace, and Knowledge Base upload/URL/delete UI.
26. Verified FastAPI tests (`/health`, 401/200 auth, SSRF block, direct Qdrant dense search) and full Next.js production build.
