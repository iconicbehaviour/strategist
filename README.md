# NYU Strategist (4-Lens RAG)

Multi-lens strategy assistant grounded in your NYU coursework — runs locally or fully deployed with **no credit card (\$0/month)** on **Vercel** + **Render Free (Docker)** + **Pinecone Starter** + **Gemini API Free Tier**.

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

## Deploy for \$0/month (No Credit Card Required)

1. **Pinecone Starter (2 GB Free, no card)**
   - Sign up at https://app.pinecone.io.
   - Create a Serverless index:
     - **Name:** `strategist-brain`
     - **Dimensions:** `3072`
     - **Metric:** `cosine`
     - **Cloud / Region:** `AWS / us-east-1`
   - Copy your API key into `.env` as `PINECONE_API_KEY`.
   - Push all existing local vectors with **zero Gemini API calls**:
     ```bash
     python push_to_cloud.py
     ```

2. **Backend API on Render Free (Docker, no card)**
   - Sign up at https://render.com → **New → Web Service**.
   - Connect `iconicbehaviour/strategist` → Runtime: **Docker** → Instance Type: **Free** (512 MB RAM; sleeps after 15 min idle).
   - Add environment variables:
     - `GOOGLE_API_KEY`
     - `PINECONE_API_KEY`
     - `PINECONE_INDEX=strategist-brain`
     - `APP_PASSCODE` (protects your quota & coursework)
     - `ALLOWED_ORIGINS=http://localhost:3000` (update with your Vercel URL after step 3)
     - `DISABLE_RERANKER=1` *(recommended on Render Free 512 MB to stay safely under RAM limit)*

3. **Frontend UI on Vercel (Free, no card)**
   - Import `iconicbehaviour/strategist` into Vercel with **Root Directory:** `web`.
   - Set env var `NEXT_PUBLIC_API_URL` to your Render service URL (e.g. `https://nyu-strategist.onrender.com`).
   - Deploy! Then add your final Vercel URL to `ALLOWED_ORIGINS` on Render.
