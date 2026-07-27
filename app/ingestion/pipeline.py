"""
Top-level ingestion pipeline. Point it at a folder; it walks every
supported file, parses it with the right parser, and produces Chunk
objects with full source metadata attached.

Explicitly NOT handled here (see PRD Non-Goals): video/audio, anything
requiring multi-user isolation.
"""
import os
import uuid
from tqdm import tqdm

from ..config import settings
from ..models import Chunk
from .pdf_parser import parse_pdf
from .other_parsers import parse_docx, parse_txt_or_md, parse_csv
from .chunker import chunk_text


class IngestionError(Exception):
    pass


def _iter_supported_files(folder: str):
    for root, _, files in os.walk(folder):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in settings.supported_extensions:
                yield os.path.join(root, fname), ext


def ingest_file(file_path: str, ext: str) -> tuple[str, list[Chunk]]:
    doc_id = str(uuid.uuid4())
    source_file = os.path.basename(file_path)
    chunks: list[Chunk] = []

    try:
        if ext == ".pdf":
            pages = parse_pdf(file_path)
            for page in pages:
                if not page.text.strip():
                    continue
                chunks.extend(chunk_text(
                    page.text, doc_id, source_file,
                    page_number=page.page_number,
                    section_heading=page.headings[0] if page.headings else None,
                    ocr_used=page.ocr_used,
                ))

        elif ext == ".docx":
            blocks = parse_docx(file_path)
            for block in blocks:
                if not block["text"].strip():
                    continue
                chunks.extend(chunk_text(
                    block["text"], doc_id, source_file,
                    page_number=None,
                    section_heading=block["heading"],
                ))

        elif ext in (".txt", ".md"):
            text = parse_txt_or_md(file_path)
            chunks.extend(chunk_text(text, doc_id, source_file))

        elif ext == ".csv":
            text = parse_csv(file_path)
            chunks.extend(chunk_text(text, doc_id, source_file))

        else:
            raise IngestionError(f"Unsupported extension: {ext}")

    except Exception as e:
        # Fail loudly per-file, don't crash the whole batch. The PRD's
        # own success metric requires ingestion to survive a messy
        # real-world document set, not just clean test files.
        print(f"[ERROR] Failed to ingest {file_path}: {e}")
        return doc_id, []

    return doc_id, chunks


class FileIngestResult:
    """Groups one file's ingestion output together with its metadata,
    so callers (the API layer) can register it in the document
    registry without re-deriving anything."""
    def __init__(self, file_path: str, ext: str, doc_id: str, chunks: list[Chunk]):
        self.file_path = file_path
        self.ext = ext
        self.doc_id = doc_id
        self.chunks = chunks
        self.filename = os.path.basename(file_path)
        self.size_bytes = os.path.getsize(file_path) if os.path.isfile(file_path) else 0
        self.ocr_chunk_count = sum(1 for c in chunks if c.ocr_used)


def ingest_folder(folder: str, show_progress: bool = True) -> list[FileIngestResult]:
    files = list(_iter_supported_files(folder))
    results: list[FileIngestResult] = []
    iterator = tqdm(files, desc="Ingesting") if show_progress else files

    for file_path, ext in iterator:
        doc_id, chunks = ingest_file(file_path, ext)
        results.append(FileIngestResult(file_path, ext, doc_id, chunks))

    return results
