# Local AI Document Assistant — Phase 3

Fully local, offline RAG system: hybrid retrieval (BM25 + vector),
cross-encoder re-ranking, grounded generation with mandatory citations,
and a self-verification pass. No external/paid APIs at any point.

## What "Phase 3" means here (per the PRD's own phasing)

This build includes everything through Phase 3:
- Ingestion: PDF (+ OCR fallback), DOCX, TXT, MD, CSV
- Hybrid retrieval + cross-encoder re-ranking
- Grounded answer generation with forced refusal when evidence is weak
- Self-verification pass (claim-level, consistency-only — see warnings below)
- Citation UI with source passages
- Basic keyword search/browse

**Not included, on purpose:** multi-tenant support (Phase 4). Adding
multiple users is a real architectural rework, not a config flag —
don't bolt it on later without planning it.

## Before you run this, you still owe yourself answers to (PRD Section 11):

1. **What hardware is this running on?** This determines which
   `llm_model` in `app/config.py` is even viable. An 8B model needs
   roughly 8-10GB RAM (quantized) minimum for tolerable speed. If
   you're on a laptop with 8GB RAM total, drop to a smaller model
   (e.g. `phi3:mini` or `llama3.2:3b`) or accept slow, painful latency.
2. **What's your eval set?** You cannot claim "this works" without a
   set of question → expected answer → expected source triples to
   test against. Build ~20-30 of these from your actual document set
   before you trust any output.
3. **Query latency target** — `settings.query_latency_target_seconds`
   is a placeholder (15s). Time actual queries on your hardware and
   set a real number.

## Setup

```bash
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements.txt

# System dependency for OCR fallback (scanned PDFs)
# macOS: brew install tesseract
# Ubuntu: sudo apt install tesseract-ocr

# Install and start Ollama separately: https://ollama.com
ollama pull llama3.1:8b          # or a smaller model per your hardware
ollama serve                     # must be running before you start the app
```

## Run

```bash
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000

## Ingest documents

Either upload one at a time through the UI, or batch-ingest a folder:

```bash
curl -X POST http://localhost:8000/ingest/folder \
  -H "Content-Type: application/json" \
  -d '{"folder_path": "/path/to/your/documents"}'
```

## What's new: real pipeline telemetry, not decoration

The frontend now surfaces data that previously existed only in backend logs:

- **Retrieval pipeline trace** — every answer shows the actual BM25/vector/fusion/rerank candidate counts and per-stage timing (retrieval, generation, verification, total) for that specific query. This required backend changes: `retrieve_with_trace()` in `rerank.py` and a new `RetrievalTrace` model, wired through `query_service.py` with real `time.perf_counter()` measurements — not simulated.
- **Confidence meter** — a supported/unsupported ratio computed from the actual claim-verification results, not a hardcoded number.
- **Live index stats in the header** (`/stats` endpoint) — document and chunk counts, refreshed after every ingest/delete action.

All of this was run end-to-end against the real FastAPI app, ChromaDB, and BM25 index (embeddings, cross-encoder, and the LLM call were stubbed — the three things unreachable from the sandbox this was built in). The trace panel and confidence meter JS functions were also executed directly in Node with sample data to confirm they render the right numbers, not just that they parse.

## What's new since the first version

- **Document registry** — every ingested file is tracked (filename, type, size, chunk count, OCR usage, timestamp) so the Library tab shows what's actually indexed instead of being a black box.
- **Re-ingesting a file replaces it** instead of duplicating it. Upload `report.pdf` twice and you get one current copy in the index, not two.
- **Search filters** — by document name, file type, and ingestion date, per PRD Section 6.6. Previously the search endpoint had no filters at all despite the PRD requiring them.
- **Delete from the index** — remove a document's chunks without touching the original file on disk (deleting source files is a separate, more destructive action and isn't tied to index management here on purpose).

## Bugs found and fixed while testing this (not just claimed — actually run against the real FastAPI app, ChromaDB, and BM25 index, with only the embedding model and Ollama LLM call stubbed out since this sandbox can't reach either)

1. **Claim-splitting regex silently failed** whenever a `[chunk:ID]` citation tag sat between two sentences — which is exactly where the generation prompt places them. The verifier would have treated an entire multi-sentence answer as one unsplittable claim. Fixed and confirmed against synthetic LLM-style output.
2. **BM25 relevance filter discarded real matches.** The original code dropped any result with a score ≤ 0, but BM25's IDF term can go negative in small corpora when a search term appears in most/all indexed chunks — a genuine match scored -0.667 in testing and was being silently thrown away. Fixed to only exclude true zero-overlap results.
3. **Date filter crashed on any input.** Comparing a user-typed date like `2024-01-01` (timezone-naive) against stored ingestion timestamps (timezone-aware) raised a `TypeError` — this would have broken `/search` the first time anyone used `date_from` or `date_to`. Fixed by normalizing user input to UTC before comparing.

## What still hasn't been tested (and can't be, in the environment these were built in)

Embeddings, cross-encoder reranking, and LLM generation/verification all require either a huggingface.co model download or a running Ollama server — neither reachable from the sandbox this was built in. Everything else (ingestion parsing, chunking, the registry, BM25, ChromaDB storage/deletion, all API routes) was run for real, not just unit-tested in isolation. Confirm the LLM-dependent paths (`/query`) work on your machine before trusting them; the plumbing around them has been checked, the model calls themselves haven't.

## Honest limitations, restated so you don't forget them mid-build

- **Verification ≠ fact-checking.** It's a second local LLM call
  checking the first one's claims against retrieved text. Both calls
  can share the same blind spots. Never market this as "verified
  true" — only "checked against your documents."
- **Local model quality ceiling.** An 8B local model will make more
  reasoning errors than a frontier cloud model. That's the tradeoff
  you accepted by requiring zero external APIs — don't be surprised
  by it later.
- **OCR quality varies.** If a meaningful share of your documents are
  scans, test that subset separately before trusting the pipeline on
  your full library.
- **Single-tenant only.** Do not deploy this as-is for multiple users
  sharing one instance — there's no data isolation between "users"
  because there's no concept of a user in this build.
