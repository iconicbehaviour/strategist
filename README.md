# NYU Strategist (4-Lens RAG)

Multi-lens strategy assistant grounded in your NYU coursework — runs locally or fully deployed on **\$0/month free tiers** (**Vercel** + **Hugging Face Spaces Docker** + **Qdrant Cloud** + **Gemini API**).

See [SYSTEM.md](SYSTEM.md) for the live architecture diagram and developer build log.

## Quick Start (Local CLI)

```bash
cp .env.example .env   # add GOOGLE_API_KEY
source .venv/bin/activate
python ingest.py --fetch-only   # cache web/YouTube links (0 API quota)
python ingest.py                # resume-safe indexing
python strategist.py "Your strategy question"
python eval.py --compare --use-router
```

## Run Full Web App Locally

Terminal 1 (FastAPI backend on `:7860`):
```bash
source .venv/bin/activate
uvicorn api:app --reload --port 7860
```

Terminal 2 (Next.js UI on `:3000`):
```bash
cd web
cp .env.example .env.local
npm run dev
```

## Deploy for \$0/month (Option B)

1. **Qdrant Cloud Free (1 GB, no card)**
   - Create a cluster at https://cloud.qdrant.io.
   - Add `QDRANT_URL` and `QDRANT_API_KEY` to `.env`.
   - Copy your existing local vectors with **zero Gemini API calls**:
     ```bash
     python push_to_cloud.py
     ```

2. **Backend API on Hugging Face Spaces (Docker, Free)**
   - Create a new Space → SDK: **Docker** → set visibility to **Private** (recommended).
   - Push this repo root (keep `knowledge_base/` and `.env` ignored via `.gitignore`!).
   - In Space **Settings → Variables & Secrets**, add:
     - `GOOGLE_API_KEY` (Secret)
     - `QDRANT_URL` (Secret)
     - `QDRANT_API_KEY` (Secret)
     - `APP_PASSCODE` (Secret — protects your quota & coursework)
     - `ALLOWED_ORIGINS` (Variable — e.g. `https://your-app.vercel.app`)

3. **Frontend UI on Vercel (Free)**
   - Import the repo into Vercel with **Root Directory:** `web`.
   - Set env var `NEXT_PUBLIC_API_URL` to your Hugging Face Space URL (e.g. `https://YOUR-USER-YOUR-SPACE.hf.space`).
   - Deploy! Then copy your final Vercel domain back into `ALLOWED_ORIGINS` on HF Spaces.
