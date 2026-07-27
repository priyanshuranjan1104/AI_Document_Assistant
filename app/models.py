"""Shared data structures. Kept dependency-free (pydantic only) so
every module can import this without circular imports."""
from typing import Optional
from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_file: str
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    char_start: int
    char_end: int
    text: str
    # populated after embedding
    ocr_used: bool = False


class RetrievedChunk(BaseModel):
    chunk: Chunk
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None
    fused_score: Optional[float] = None


class Citation(BaseModel):
    source_file: str
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    quoted_passage: str
    chunk_id: str


class AnswerClaim(BaseModel):
    text: str
    supported: bool
    citations: list[Citation] = []


class RetrievalTrace(BaseModel):
    """Real numbers from the actual pipeline run, not decoration.
    Exists so the frontend can show what genuinely happened during a
    query instead of a generic 'thinking...' spinner."""
    vector_candidates: int
    bm25_candidates: int
    fused_candidates: int
    reranked_candidates: int
    retrieval_ms: float
    generation_ms: float
    verification_ms: float
    total_ms: float


class AnswerResponse(BaseModel):
    question: str
    answer_text: str
    claims: list[AnswerClaim]
    refused: bool
    refusal_reason: Optional[str] = None
    citations: list[Citation]
    retrieved_chunk_count: int
    trace: Optional[RetrievalTrace] = None
    verification_note: str = (
        "This answer was checked for consistency with retrieved documents "
        "only. It is NOT a fact-check against outside truth."
    )


class DocumentRecord(BaseModel):
    """One entry per ingested file. This is what makes the library
    'browsable' instead of a black box you can only push files into."""
    doc_id: str
    filename: str
    file_type: str          # extension without the dot, e.g. "pdf"
    ingested_at: str        # ISO 8601 timestamp
    chunk_count: int
    ocr_chunk_count: int
    size_bytes: int
