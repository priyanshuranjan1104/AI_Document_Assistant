"""
A lightweight registry of ingested documents, persisted as a single
JSON file. This is deliberately NOT a database — at the PRD's stated
scale (100s-1000s of documents, single user) a JSON file is simpler,
inspectable, and sufficient. If this ever needs to survive concurrent
writers (multi-tenant, Phase 4 territory), replace this with a real
table; don't patch around it with more file-locking.
"""
import json
import os
import threading
from datetime import datetime, timezone
from ..config import settings
from ..models import DocumentRecord

_lock = threading.Lock()


def _registry_path() -> str:
    return os.path.join(settings.index_dir, "registry.json")


def _load() -> dict[str, dict]:
    path = _registry_path()
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            # Corrupt registry shouldn't crash the app; start fresh
            # rather than silently losing ingestion visibility forever.
            print(f"[WARN] Registry file at {path} is corrupt; starting fresh.")
            return {}


def _save(data: dict[str, dict]) -> None:
    os.makedirs(settings.index_dir, exist_ok=True)
    path = _registry_path()
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)  # atomic on POSIX, avoids partial writes


def find_by_filename(filename: str) -> DocumentRecord | None:
    with _lock:
        data = _load()
    for record in data.values():
        if record["filename"] == filename:
            return DocumentRecord(**record)
    return None


def register_document(
    doc_id: str,
    filename: str,
    file_type: str,
    chunk_count: int,
    ocr_chunk_count: int,
    size_bytes: int,
) -> DocumentRecord:
    record = DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        file_type=file_type.lstrip("."),
        ingested_at=datetime.now(timezone.utc).isoformat(),
        chunk_count=chunk_count,
        ocr_chunk_count=ocr_chunk_count,
        size_bytes=size_bytes,
    )
    with _lock:
        data = _load()
        data[doc_id] = record.model_dump()
        _save(data)
    return record


def list_documents() -> list[DocumentRecord]:
    with _lock:
        data = _load()
    records = [DocumentRecord(**r) for r in data.values()]
    return sorted(records, key=lambda r: r.ingested_at, reverse=True)


def get_document(doc_id: str) -> DocumentRecord | None:
    with _lock:
        data = _load()
    record = data.get(doc_id)
    return DocumentRecord(**record) if record else None


def remove_document(doc_id: str) -> None:
    with _lock:
        data = _load()
        data.pop(doc_id, None)
        _save(data)
