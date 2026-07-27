"""
Chunking that respects paragraph/section boundaries instead of
blind fixed-size splitting (PRD explicitly calls this out as a
requirement, not a nice-to-have — arbitrary splits break sentences
mid-thought and wreck retrieval precision).
"""
import re
import uuid
from ..config import settings
from ..models import Chunk


def _split_into_paragraphs(text: str) -> list[str]:
    paras = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paras if p.strip()]


def chunk_text(
    text: str,
    doc_id: str,
    source_file: str,
    page_number: int | None = None,
    section_heading: str | None = None,
    ocr_used: bool = False,
) -> list[Chunk]:
    """
    Greedily accumulate paragraphs until we hit the target chunk size,
    then start a new chunk carrying the last paragraph forward as
    overlap. This keeps chunks semantically coherent rather than
    cutting mid-sentence.
    """
    paragraphs = _split_into_paragraphs(text)
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    current_paras: list[str] = []
    current_len = 0
    char_cursor = 0

    def flush(start_offset: int) -> int:
        nonlocal current_paras, current_len
        if not current_paras:
            return start_offset
        chunk_text_str = "\n\n".join(current_paras)
        if len(chunk_text_str) >= settings.min_chunk_chars or not chunks:
            chunks.append(Chunk(
                chunk_id=str(uuid.uuid4()),
                doc_id=doc_id,
                source_file=source_file,
                page_number=page_number,
                section_heading=section_heading,
                char_start=start_offset,
                char_end=start_offset + len(chunk_text_str),
                text=chunk_text_str,
                ocr_used=ocr_used,
            ))
        else:
            # Too small on its own -> merge into previous chunk instead
            # of emitting a near-empty orphan chunk.
            if chunks:
                prev = chunks[-1]
                merged_text = prev.text + "\n\n" + chunk_text_str
                chunks[-1] = prev.model_copy(update={
                    "text": merged_text,
                    "char_end": prev.char_end + len(chunk_text_str),
                })
        new_start = start_offset + len(chunk_text_str)
        current_paras = []
        current_len = 0
        return new_start

    for para in paragraphs:
        if current_len + len(para) > settings.chunk_target_chars and current_paras:
            overlap_para = current_paras[-1]
            char_cursor = flush(char_cursor)
            # carry the last paragraph forward so context isn't lost
            # at the boundary (this is the "overlap" in overlapping chunks)
            if len(overlap_para) <= settings.chunk_overlap_chars:
                current_paras.append(overlap_para)
                current_len += len(overlap_para)
        current_paras.append(para)
        current_len += len(para)

    flush(char_cursor)
    return chunks
