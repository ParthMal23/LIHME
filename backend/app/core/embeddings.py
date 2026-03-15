import math

import httpx
from app.core.config import OLLAMA_BASE_URL, EMBED_MODEL


def normalize_vector(vec: list[float]) -> list[float]:
    """Normalize a vector to unit length (L2 norm = 1).

    For unit vectors, L2^2 = 2 - 2*cos(theta), making L2 distance
    and cosine similarity directly related and thresholds consistent.

    Returns the zero vector unchanged to avoid division by zero.
    """
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


async def get_embedding(text: str) -> list[float]:
    """Get embedding vector from Ollama nomic-embed-text model.

    The returned vector is L2-normalized to unit length.
    """
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        return normalize_vector(data["embeddings"][0])
