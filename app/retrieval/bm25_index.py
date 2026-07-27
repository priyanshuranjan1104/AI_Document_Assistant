"""
BM25 keyword search, kept as a separate in-memory index alongside the
vector store (hybrid retrieval per PRD 6.2). Rebuilt on ingestion and
cached; for 1000s of chunks this is still cheap enough to hold in RAM,
but if the library grows past that, this is the first thing that needs
to move to a persistent BM25 index (e.g. via Elasticsearch/OpenSearch)
instead of rebuilding from scratch each time.
"""
import re
from rank_bm25 import BM25Okapi
from ..models import Chunk
from .vector_store import get_all_chunks

_bm25_cache: dict = {"index": None, "chunks": [], "tokenized": []}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_bm25_index() -> None:
    chunks = get_all_chunks()
    tokenized = [_tokenize(c.text) for c in chunks]
    _bm25_cache["index"] = BM25Okapi(tokenized) if tokenized else None
    _bm25_cache["chunks"] = chunks
    _bm25_cache["tokenized"] = tokenized


def bm25_search(query: str, top_k: int) -> list[tuple[Chunk, float]]:
    if _bm25_cache["index"] is None:
        build_bm25_index()
    index = _bm25_cache["index"]
    if index is None:
        return []

    scores = index.get_scores(_tokenize(query))
    ranked = sorted(
        zip(_bm25_cache["chunks"], scores), key=lambda x: x[1], reverse=True
    )[:top_k]
    # NOTE: this used to filter on `score > 0`, which silently discards
    # real matches. BM25's IDF term can go negative in small corpora
    # (e.g. a term appearing in most/all indexed chunks), so a chunk
    # with genuine term overlap can still score below zero. A score of
    # exactly 0.0 means no term overlap at all — that's the actual
    # "not a match" signal, confirmed directly against a real corpus
    # where a true match scored -0.667 and would have been dropped.
    return [(chunk, score) for chunk, score in ranked if score != 0]
