"""ChromaDB-backed local vector store. Runs fully embedded (no server
process needed) and persists to disk under settings.index_dir."""
from functools import lru_cache
from ..config import settings
from ..models import Chunk
from .embeddings import embed_texts, embed_query


@lru_cache(maxsize=1)
def _get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=settings.index_dir)
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Chunk]) -> None:
    if not chunks:
        return
    collection = _get_collection()
    embeddings = embed_texts([c.text for c in chunks])
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[{
            "doc_id": c.doc_id,
            "source_file": c.source_file,
            "page_number": c.page_number or -1,
            "section_heading": c.section_heading or "",
            "char_start": c.char_start,
            "char_end": c.char_end,
            "ocr_used": c.ocr_used,
        } for c in chunks],
    )


def vector_search(query: str, top_k: int) -> list[tuple[Chunk, float]]:
    collection = _get_collection()
    query_embedding = embed_query(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    output = []
    if not results["ids"] or not results["ids"][0]:
        return output

    for i, chunk_id in enumerate(results["ids"][0]):
        meta = results["metadatas"][0][i]
        text = results["documents"][0][i]
        # Chroma returns cosine distance; convert to a similarity score
        distance = results["distances"][0][i]
        similarity = 1 - distance

        chunk = Chunk(
            chunk_id=chunk_id,
            doc_id=meta["doc_id"],
            source_file=meta["source_file"],
            page_number=None if meta["page_number"] == -1 else meta["page_number"],
            section_heading=meta["section_heading"] or None,
            char_start=meta["char_start"],
            char_end=meta["char_end"],
            text=text,
            ocr_used=meta.get("ocr_used", False),
        )
        output.append((chunk, similarity))

    return output


def get_all_chunks() -> list[Chunk]:
    """Used to (re)build the BM25 index, which needs the full corpus
    in memory rather than a similarity query."""
    collection = _get_collection()
    raw = collection.get()
    chunks = []
    for i, chunk_id in enumerate(raw["ids"]):
        meta = raw["metadatas"][i]
        text = raw["documents"][i]
        chunks.append(Chunk(
            chunk_id=chunk_id,
            doc_id=meta["doc_id"],
            source_file=meta["source_file"],
            page_number=None if meta["page_number"] == -1 else meta["page_number"],
            section_heading=meta["section_heading"] or None,
            char_start=meta["char_start"],
            char_end=meta["char_end"],
            text=text,
            ocr_used=meta.get("ocr_used", False),
        ))
    return chunks


def delete_chunks_by_doc_id(doc_id: str) -> None:
    """Removes every chunk belonging to a document. Used both when a
    document is deleted from the library, and when a file with the
    same name is re-ingested (old chunks must go, or the index
    silently accumulates duplicates forever)."""
    collection = _get_collection()
    collection.delete(where={"doc_id": doc_id})
