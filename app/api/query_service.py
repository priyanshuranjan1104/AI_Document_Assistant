import time
from ..models import AnswerResponse, RetrievalTrace
from ..retrieval.rerank import retrieve_with_trace
from ..generation.answer import generate_answer, extract_citations
from ..generation.verify import verify_claims

REFUSAL_MARKERS = (
    "i don't have any indexed content",
    "i don't have enough information",
    "cannot be determined from",
    "the excerpts do not contain",
    "not enough information",
)


def _looks_like_refusal(answer_text: str) -> bool:
    lowered = answer_text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def _build_trace(stage_counts: dict, generation_ms: float, verification_ms: float, t_start: float) -> RetrievalTrace:
    total_ms = (time.perf_counter() - t_start) * 1000
    return RetrievalTrace(
        vector_candidates=stage_counts["vector_candidates"],
        bm25_candidates=stage_counts["bm25_candidates"],
        fused_candidates=stage_counts["fused_candidates"],
        reranked_candidates=stage_counts["reranked_candidates"],
        retrieval_ms=stage_counts["retrieval_ms"],
        generation_ms=generation_ms,
        verification_ms=verification_ms,
        total_ms=total_ms,
    )


def answer_question(question: str) -> AnswerResponse:
    t_start = time.perf_counter()

    retrieved, stage_counts = retrieve_with_trace(question)

    t_before_generation = time.perf_counter()
    answer_text = generate_answer(question, retrieved)
    generation_ms = (time.perf_counter() - t_before_generation) * 1000

    refused = _looks_like_refusal(answer_text) or not retrieved

    if refused:
        trace = _build_trace(stage_counts, generation_ms, verification_ms=0.0, t_start=t_start)
        return AnswerResponse(
            question=question,
            answer_text=answer_text,
            claims=[],
            refused=True,
            refusal_reason="Retrieved content did not support a confident answer.",
            citations=[],
            retrieved_chunk_count=len(retrieved),
            trace=trace,
        )

    t_before_verification = time.perf_counter()
    claims = verify_claims(answer_text, retrieved)
    verification_ms = (time.perf_counter() - t_before_verification) * 1000
    citations = extract_citations(answer_text, retrieved)

    trace = _build_trace(stage_counts, generation_ms, verification_ms, t_start)

    # If verification stripped out every claim as unsupported, treat
    # the whole answer as a refusal rather than showing an empty
    # "confident-looking" answer with nothing backing it.
    if claims and not any(c.supported for c in claims):
        return AnswerResponse(
            question=question,
            answer_text=(
                "I generated a draft answer, but none of its claims could "
                "be verified against the retrieved source material, so I'm "
                "not returning it as reliable."
            ),
            claims=claims,
            refused=True,
            refusal_reason="All claims failed verification against retrieved chunks.",
            citations=[],
            retrieved_chunk_count=len(retrieved),
            trace=trace,
        )

    return AnswerResponse(
        question=question,
        answer_text=answer_text,
        claims=claims,
        refused=False,
        citations=citations,
        retrieved_chunk_count=len(retrieved),
        trace=trace,
    )
