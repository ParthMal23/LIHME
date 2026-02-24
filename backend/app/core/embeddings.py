import httpx
from app.core.config import OLLAMA_BASE_URL, EMBED_MODEL


async def get_embedding(text: str) -> list[float]:
    """Get embedding vector from Ollama nomic-embed-text model."""
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["embeddings"][0]
