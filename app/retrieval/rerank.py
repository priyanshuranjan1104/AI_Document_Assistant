"""
Fuses BM25 and vector search results (reciprocal rank fusion — robust
to the two systems having wildly different score scales), then
re-ranks the fused candidates with a cross-encoder before they're
passed to the LLM. This ordering matters: RRF is cheap and just needs
to get good candidates into a shortlist; the cross-encoder is
expensive per-pair, so it only runs on that shortlist, not the whole
corpus.
"""
from functools import lru_cache
import time
from ..config import settings
from ..models import Chunk, RetrievedChunk
from .vector_store import vector_search
from .bm25_index import bm25_search


def _reciprocal_rank_fusion(
    vector_results: list[tuple[Chunk, float]],
    bm25_results: list[tuple[Chunk, float]],
    k: int = 60,
) -> dict[str, RetrievedChunk]:
    fused: dict[str, RetrievedChunk] = {}

    for rank, (chunk, score) in enumerate(vector_results):
        rc = fused.setdefault(chunk.chunk_id, RetrievedChunk(chunk=chunk, fused_score=0.0))
        rc.vector_score = score
        rc.fused_score += 1.0 / (k + rank + 1)

    for rank, (chunk, score) in enumerate(bm25_results):
        rc = fused.setdefault(chunk.chunk_id, RetrievedChunk(chunk=chunk, fused_score=0.0))
        rc.bm25_score = score
        rc.fused_score += 1.0 / (k + rank + 1)

    return fused


@lru_cache(maxsize=1)
def _get_cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(settings.reranker_model)


def _cross_encoder_rerank(query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
    if not candidates:
        return []
    model = _get_cross_encoder()
    pairs = [(query, rc.chunk.text) for rc in candidates]
    scores = model.predict(pairs)
    for rc, score in zip(candidates, scores):
        rc.rerank_score = float(score)
    return sorted(candidates, key=lambda rc: rc.rerank_score, reverse=True)


def _retrieve_core(query: str) -> tuple[list[RetrievedChunk], dict]:
    """Runs the actual hybrid-retrieval pipeline and reports real
    counts/timing at each stage. Both `retrieve()` (existing callers)
    and `retrieve_with_trace()` (used where the UI shows pipeline
    internals) go through this single implementation, so the reported
    numbers can never drift from what actually ran."""
    t0 = time.perf_counter()

    vector_results = vector_search(query, settings.top_k_vector)
    bm25_results = bm25_search(query, settings.top_k_bm25)

    fused = _reciprocal_rank_fusion(vector_results, bm25_results)
    fused_sorted = sorted(fused.values(), key=lambda rc: rc.fused_score, reverse=True)
    shortlist = fused_sorted[: settings.top_k_after_fusion]

    reranked = _cross_encoder_rerank(query, shortlist)
    final = reranked[: settings.top_k_after_rerank]

    elapsed_ms = (time.perf_counter() - t0) * 1000
    stage_counts = {
        "vector_candidates": len(vector_results),
        "bm25_candidates": len(bm25_results),
        "fused_candidates": len(shortlist),
        "reranked_candidates": len(final),
        "retrieval_ms": elapsed_ms,
    }
    return final, stage_counts


def retrieve(query: str) -> list[RetrievedChunk]:
    results, _ = _retrieve_core(query)
    return results


def retrieve_with_trace(query: str) -> tuple[list[RetrievedChunk], dict]:
    """Same retrieval as `retrieve()`, but also returns real stage
    counts and timing for display in the UI's pipeline trace panel."""
    return _retrieve_core(query)
