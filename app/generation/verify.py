"""
Self-verification layer (PRD 6.4). Important to be honest about what
this is: a SECOND LOCAL MODEL CALL checking the first model's claims
against the retrieved text. It is a consistency check, not a truth
check, and a model can share blind spots with itself. Don't let the
UI or docs oversell this as "fact-checked."
"""
import re
from ..models import RetrievedChunk, AnswerClaim, Citation
from .llm_client import call_llm

VERIFY_SYSTEM_PROMPT = """You are a strict fact-checker. You will be given \
a set of source excerpts and a list of claims. For EACH claim, determine \
whether it is directly and explicitly supported by the excerpts.

Respond with one line per claim in this exact format:
CLAIM_INDEX | SUPPORTED or NOT_SUPPORTED | one-sentence reason

Be strict: if a claim adds information, generalizes, or infers beyond \
what the excerpt explicitly states, mark it NOT_SUPPORTED."""


def _split_into_claims(answer_text: str) -> list[str]:
    """Split on sentence boundaries, keeping each sentence's [chunk:ID]
    tag(s) attached to it. Citation tags sit AFTER the sentence-ending
    punctuation (e.g. 'in 2025. [chunk:abc]'), so the split must allow
    for an optional tag between the punctuation and the next capital
    letter — a plain '(?<=[.!?])\\s+(?=[A-Z])' split misses this
    entirely and was verified to fail on real LLM-style output."""
    text = answer_text.strip()
    # Split BEFORE a sentence that starts with a capital letter, where
    # the previous sentence ended in .!? optionally followed by one or
    # more [chunk:ID] tags.
    pattern = r'(?<=[.!?])(?:\s*\[chunk:[a-f0-9\-]+\])*\s+(?=[A-Z])'
    # A single capturing group makes re.split return
    # [text, sep, text, sep, ..., text] -> odd indices are separators.
    # NOTE: checking `re.fullmatch(pattern, part)` on an isolated piece
    # does NOT work here, because the lookbehind `(?<=[.!?])` has
    # nothing to look behind at once the string is sliced out -
    # verified this failing case directly before switching to index
    # parity instead.
    parts = re.split(f'({pattern})', text)
    sentences = []
    buf = ""
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # this piece is a separator: optional tag(s) + whitespace.
            # any [chunk:ID] tags in it belong to the sentence just finished
            tags = re.findall(r'\[chunk:[a-f0-9\-]+\]', part)
            if tags:
                buf += " " + " ".join(tags)
            sentences.append(buf.strip())
            buf = ""
        else:
            buf += part
    if buf.strip():
        sentences.append(buf.strip())
    return [s for s in sentences if s]


def _build_verify_prompt(claims: list[str], chunks: list[RetrievedChunk]) -> str:
    excerpts_text = "\n\n---\n\n".join(
        f"[chunk:{rc.chunk.chunk_id}]\n{rc.chunk.text}" for rc in chunks
    )
    claims_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
    return f"""Source excerpts:

{excerpts_text}

Claims to check:
{claims_text}"""


def verify_claims(
    answer_text: str, chunks: list[RetrievedChunk]
) -> list[AnswerClaim]:
    raw_claims = _split_into_claims(answer_text)
    if not raw_claims:
        return []

    chunk_lookup = {rc.chunk.chunk_id: rc.chunk for rc in chunks}
    prompt = _build_verify_prompt(raw_claims, chunks)
    verdict_text = call_llm(VERIFY_SYSTEM_PROMPT, prompt)

    verdicts = {}
    for line in verdict_text.splitlines():
        m = re.match(r"\s*(\d+)\s*\|\s*(SUPPORTED|NOT_SUPPORTED)", line, re.IGNORECASE)
        if m:
            verdicts[int(m.group(1))] = m.group(2).upper() == "SUPPORTED"

    results = []
    for i, claim_text in enumerate(raw_claims, start=1):
        cited_ids = re.findall(r"\[chunk:([a-f0-9\-]+)\]", claim_text)
        citations = [
            Citation(
                source_file=chunk_lookup[cid].source_file,
                page_number=chunk_lookup[cid].page_number,
                section_heading=chunk_lookup[cid].section_heading,
                quoted_passage=chunk_lookup[cid].text[:400],
                chunk_id=cid,
            )
            for cid in cited_ids if cid in chunk_lookup
        ]
        # Default to unsupported if the verifier didn't return a clear
        # verdict for this claim — fail closed, not open.
        supported = verdicts.get(i, False)
        results.append(AnswerClaim(
            text=re.sub(r"\[chunk:[a-f0-9\-]+\]", "", claim_text).strip(),
            supported=supported,
            citations=citations,
        ))

    return results
