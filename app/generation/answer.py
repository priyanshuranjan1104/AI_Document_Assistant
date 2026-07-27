"""
Generates an answer strictly from retrieved chunks. The prompt design
does two things the PRD requires as hard requirements, not nice-to-haves:
1. Forces refusal/hedging when evidence doesn't support a confident answer
2. Forces every factual sentence to carry a [chunk_id] tag so the
   verification pass and citation UI have something concrete to check
"""
import re
from ..models import RetrievedChunk, Citation
from .llm_client import call_llm

SYSTEM_PROMPT = """You are a document Q&A assistant. You may ONLY use the \
provided source excerpts to answer. You must NOT use outside knowledge.

Rules you must follow exactly:
1. Every factual sentence you write MUST end with a citation tag \
referencing the chunk it came from, in the form [chunk:ID].
2. If the excerpts do not contain enough information to answer \
confidently, say so explicitly instead of guessing. Do not fill gaps \
with plausible-sounding information.
3. Do not combine information across chunks to infer something that \
isn't explicitly stated in at least one of them.
4. Keep the answer concise and directly responsive to the question."""


def _build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    excerpt_blocks = []
    for rc in chunks:
        c = rc.chunk
        location = f"{c.source_file}"
        if c.page_number:
            location += f", page {c.page_number}"
        if c.section_heading:
            location += f", section '{c.section_heading}'"
        excerpt_blocks.append(
            f"[chunk:{c.chunk_id}] (source: {location})\n{c.text}"
        )

    excerpts_text = "\n\n---\n\n".join(excerpt_blocks)
    return f"""Source excerpts:

{excerpts_text}

Question: {question}

Answer using ONLY the excerpts above, with [chunk:ID] tags on every \
factual sentence."""


def generate_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return (
            "I don't have any indexed content relevant to this question. "
            "I can't answer it from the document library."
        )
    prompt = _build_user_prompt(question, chunks)
    return call_llm(SYSTEM_PROMPT, prompt)


def extract_citations(answer_text: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Pulls [chunk:ID] tags out of the generated answer and maps them
    back to full chunk metadata for the UI."""
    chunk_lookup = {rc.chunk.chunk_id: rc.chunk for rc in chunks}
    cited_ids = set(re.findall(r"\[chunk:([a-f0-9\-]+)\]", answer_text))

    citations = []
    for cid in cited_ids:
        chunk = chunk_lookup.get(cid)
        if chunk:
            citations.append(Citation(
                source_file=chunk.source_file,
                page_number=chunk.page_number,
                section_heading=chunk.section_heading,
                quoted_passage=chunk.text[:400],
                chunk_id=chunk.chunk_id,
            ))
    return citations
