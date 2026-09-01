import os
from functools import lru_cache

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("EMBED_API_KEY")
MODEL_ID = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EXPECTED_DIM = int(os.getenv("EMBED_DIM", "384"))

app = FastAPI(title="Internexus Embed")

class EmbedIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)

class EmbedOut(BaseModel):
    model: str
    dim: int
    embeddings: list[list[float]]

@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_ID)

def check_key(x_embed_key: str | None) -> None:
    if not x_embed_key or x_embed_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_ID, "dim": EXPECTED_DIM}

@app.post("/v1/embed", response_model=EmbedOut)
def embed(body: EmbedIn, x_embed_key: str | None = Header(default=None)):
    check_key(x_embed_key)
    cleaned = [t.replace("\x00", " ").strip()[:8000] or " " for t in body.texts]
    vectors = get_model().encode(cleaned, normalize_embeddings=True).tolist()
    if vectors and len(vectors[0]) != EXPECTED_DIM:
        raise HTTPException(status_code=500, detail="Embedding dimension mismatch")
    return EmbedOut(model=MODEL_ID, dim=EXPECTED_DIM, embeddings=vectors)