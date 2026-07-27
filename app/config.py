"""
Central configuration. Every 'placeholder' value the PRD flagged as
undefined (Section 7, Section 11) lives here so you are FORCED to
set it consciously instead of it hiding inside code.
"""
import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    # --- Paths ---
    library_dir: str = os.environ.get("DOC_LIBRARY_DIR", "./data/library")
    index_dir: str = os.environ.get("DOC_INDEX_DIR", "./data/index")
    chroma_collection: str = "documents"

    # --- Chunking ---
    chunk_target_chars: int = 1200          # ~ soft target, not hard cutoff
    chunk_overlap_chars: int = 200
    min_chunk_chars: int = 200              # avoid tiny orphan chunks

    # --- Embeddings ---
    # all-MiniLM-L6-v2: 384-dim, ~90MB, CPU-friendly. Swap for a larger
    # model (e.g. bge-base-en-v1.5) if you have GPU/RAM headroom and
    # need better retrieval quality.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Hybrid retrieval ---
    top_k_vector: int = 20
    top_k_bm25: int = 20
    top_k_after_fusion: int = 15
    top_k_after_rerank: int = 6             # what actually goes to the LLM

    # --- Reranker ---
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- LLM (via Ollama, must be running locally: `ollama serve`) ---
    # YOU must decide this based on your hardware. Defaults assume a
    # machine with at least 16GB RAM and no dedicated GPU.
    llm_model: str = os.environ.get("DOC_LLM_MODEL", "llama3.1:8b")
    llm_temperature: float = 0.1            # low temp: grounded answers, not creative ones
    llm_max_tokens: int = 800

    verification_model: str = os.environ.get("DOC_VERIFY_MODEL", "llama3.1:8b")

    # --- Non-functional targets (PRD Section 7 — YOU must fill these in
    # for real; these are placeholders that will make latency/throughput
    # untestable if left unexamined) ---
    query_latency_target_seconds: float = 15.0
    ingestion_docs_per_hour_target: int = 200

    # --- OCR ---
    ocr_enabled: bool = True
    ocr_lang: str = "eng"

    # --- Supported file types ---
    supported_extensions: tuple = (".pdf", ".docx", ".txt", ".md", ".csv")


settings = Settings()
