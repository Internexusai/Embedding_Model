FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app.py .

ENV EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV EMBED_DIM=384

EXPOSE 8090

CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-8090}
