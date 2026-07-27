"""Thin wrapper around sentence-transformers so the rest of the app
never imports the model class directly (makes it trivial to swap
models later without touching call sites)."""
from functools import lru_cache
from ..config import settings


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    return model.encode(texts, show_progress_bar=False, convert_to_numpy=True).tolist()


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]
