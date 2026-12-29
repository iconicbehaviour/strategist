FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY courses_registry.json qdrant_store.py retriever.py rag_service.py ingest.py strategist.py api.py ./

# Writable cache dir for FlashRank (Hugging Face Spaces runs as non-root uid 1000).
RUN mkdir -p /app/.models_cache && chmod -R 777 /app/.models_cache

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]
