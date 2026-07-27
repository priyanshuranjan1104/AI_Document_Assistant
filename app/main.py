import os
import shutil
from datetime import datetime, timezone
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import settings
from .ingestion.pipeline import ingest_folder, ingest_file, FileIngestResult
from .retrieval.vector_store import add_chunks, delete_chunks_by_doc_id
from .retrieval.bm25_index import build_bm25_index, bm25_search
from .api.query_service import answer_question
from .models import AnswerResponse
from .library import registry

app = FastAPI(title="Local AI Document Assistant", version="0.3.0-phase3")

os.makedirs(settings.library_dir, exist_ok=True)
os.makedirs(settings.index_dir, exist_ok=True)


class QuestionRequest(BaseModel):
    question: str


class IngestFolderRequest(BaseModel):
    folder_path: str


@app.get("/health")
def health():
    return {"status": "ok", "phase": "3", "offline": True}


def _register_or_replace(doc_id: str, filename: str, ext: str, chunks, size_bytes: int) -> dict:
    """Registers a newly ingested file. If a file with the same name
    was already indexed, its old chunks are deleted first — otherwise
    re-ingesting the same file silently duplicates it in the index
    every time, which is a real bug, not an edge case."""
    replaced = False
    existing = registry.find_by_filename(filename)
    if existing:
        delete_chunks_by_doc_id(existing.doc_id)
        registry.remove_document(existing.doc_id)
        replaced = True

    record = registry.register_document(
        doc_id=doc_id,
        filename=filename,
        file_type=ext,
        chunk_count=len(chunks),
        ocr_chunk_count=sum(1 for c in chunks if c.ocr_used),
        size_bytes=size_bytes,
    )
    return {"record": record, "replaced": replaced}


@app.post("/ingest/upload")
async def ingest_upload(file: UploadFile = File(...)):
    """Upload a single file into the library and index it immediately.
    Re-uploading a file with the same name replaces its old chunks
    rather than duplicating them."""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in settings.supported_extensions:
        return {"error": f"Unsupported file type: {ext}"}

    dest_path = os.path.join(settings.library_dir, file.filename)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    doc_id, chunks = ingest_file(dest_path, ext)
    add_chunks(chunks)

    result = _register_or_replace(doc_id, file.filename, ext, chunks, os.path.getsize(dest_path))
    build_bm25_index()  # rebuild keyword index to include new content

    return {
        "file": file.filename,
        "chunks_indexed": len(chunks),
        "ocr_pages_used": sum(1 for c in chunks if c.ocr_used),
        "replaced_previous_version": result["replaced"],
    }


@app.post("/ingest/folder")
def ingest_folder_endpoint(req: IngestFolderRequest):
    """Batch-ingest an entire folder already sitting on disk (PRD's
    primary flow: 'point the tool at a folder'). Files whose names
    match something already indexed replace the old version."""
    if not os.path.isdir(req.folder_path):
        return {"error": f"Not a valid directory: {req.folder_path}"}

    results: list[FileIngestResult] = ingest_folder(req.folder_path)

    total_chunks = 0
    total_ocr = 0
    replaced_count = 0
    failed_files = []

    for r in results:
        if not r.chunks:
            failed_files.append(r.filename)
            continue
        add_chunks(r.chunks)
        outcome = _register_or_replace(r.doc_id, r.filename, r.ext, r.chunks, r.size_bytes)
        total_chunks += len(r.chunks)
        total_ocr += r.ocr_chunk_count
        if outcome["replaced"]:
            replaced_count += 1

    build_bm25_index()

    return {
        "folder": req.folder_path,
        "files_seen": len(results),
        "chunks_indexed": total_chunks,
        "ocr_pages_used": total_ocr,
        "files_replaced": replaced_count,
        "files_failed": failed_files,
    }


@app.get("/library/documents")
def list_library_documents():
    """Lets the user see what's actually in the index — filename,
    type, chunk count, OCR usage, when it was ingested. Without this
    the library is a black box you can only push files into."""
    docs = registry.list_documents()
    return {
        "count": len(docs),
        "documents": [d.model_dump() for d in docs],
    }


@app.delete("/library/documents/{doc_id}")
def delete_library_document(doc_id: str):
    """Removes a document's chunks from the index and its record from
    the registry. Does NOT delete the original file from disk by
    default — deleting source files is destructive and shouldn't be a
    side effect of an index-management action."""
    record = registry.get_document(doc_id)
    if not record:
        return {"error": f"No document found with id {doc_id}"}

    delete_chunks_by_doc_id(doc_id)
    registry.remove_document(doc_id)
    build_bm25_index()

    return {"deleted": record.filename, "doc_id": doc_id}


@app.get("/stats")
def get_stats():
    """Real totals for the frontend's status readout — not a fake
    'system online' badge, actual counts from the registry."""
    docs = registry.list_documents()
    return {
        "total_documents": len(docs),
        "total_chunks": sum(d.chunk_count for d in docs),
        "total_ocr_chunks": sum(d.ocr_chunk_count for d in docs),
        "total_size_bytes": sum(d.size_bytes for d in docs),
    }


@app.post("/query", response_model=AnswerResponse)
def query(req: QuestionRequest):
    return answer_question(req.question)


def _parse_date(date_str: str | None) -> datetime | None:
    """Parses a user-supplied date/datetime string and normalizes it to
    UTC-aware. Without this, comparing a naive date like '2024-01-01'
    against the UTC-aware ingested_at timestamps raises TypeError —
    confirmed this crash directly before adding the fix."""
    if not date_str:
        return None
    try:
        dt = datetime.fromisoformat(date_str)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@app.get("/search")
def keyword_search(
    q: str = Query(...),
    limit: int = 20,
    source_file: str | None = None,
    file_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
):
    """Keyword search across the indexed library, independent of the
    Q&A pipeline (PRD 6.6). Supports filtering by document, file type,
    and ingestion date — all three were named explicitly in the PRD
    and were missing from the first version of this endpoint."""
    date_from_dt = _parse_date(date_from)
    date_to_dt = _parse_date(date_to)

    # Over-fetch from BM25 since filtering happens after scoring; if
    # filters are tight, a plain top-`limit` fetch could return zero
    # results even when matches exist further down the ranked list.
    candidate_pool = min(500, max(limit * 10, 50))
    raw_results = bm25_search(q, candidate_pool)

    filtered = []
    for chunk, score in raw_results:
        if source_file and source_file.lower() not in chunk.source_file.lower():
            continue
        if file_type:
            ext = os.path.splitext(chunk.source_file)[1].lstrip(".").lower()
            if ext != file_type.lstrip(".").lower():
                continue
        if date_from_dt or date_to_dt:
            doc_record = registry.get_document(chunk.doc_id)
            if not doc_record:
                continue
            ingested_dt = datetime.fromisoformat(doc_record.ingested_at)
            if date_from_dt and ingested_dt < date_from_dt:
                continue
            if date_to_dt and ingested_dt > date_to_dt:
                continue
        filtered.append((chunk, score))
        if len(filtered) >= limit:
            break

    return {
        "query": q,
        "filters_applied": {
            "source_file": source_file,
            "file_type": file_type,
            "date_from": date_from,
            "date_to": date_to,
        },
        "results": [
            {
                "source_file": chunk.source_file,
                "page_number": chunk.page_number,
                "section_heading": chunk.section_heading,
                "snippet": chunk.text[:300],
                "score": score,
            }
            for chunk, score in filtered
        ],
    }


@app.get("/document/{filename}")
def open_document(filename: str):
    """Lets the UI open the original source file for a citation."""
    path = os.path.join(settings.library_dir, filename)
    if not os.path.isfile(path):
        return {"error": "File not found"}
    return FileResponse(path)


# Serve the minimal frontend
if os.path.isdir("static"):
    app.mount("/", StaticFiles(directory="static", html=True), name="static")
