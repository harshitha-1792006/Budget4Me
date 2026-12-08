# ARTHA-LLM (BudgetForMe) — Implementation Plan

> **Source References:** [problemStatement.md](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/docs/problemStatement.md) and [architecture.md](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/docs/architecture.md).

This plan breaks the build into **10 sequential phases (Phases 0–9)** using **free models, free tools, and free-tier hosting** within Render's **512 MB RAM** limit and **`< 5s` warm latency** target.

---

## Tech Stack & Free-Tier Limits Summary

| Component | Tool / Model | Free-Tier / Resource Constraint |
| :--- | :--- | :--- |
| **Runtime** | Python 3.11 | Lightweight dependencies; **no PyTorch** |
| **PDF Extraction** | PyMuPDF (`fitz`) | Local, free, page-level extraction |
| **Embeddings** | FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX) | Local ONNX runtime; low memory footprint |
| **Vector Store** | ChromaDB (local persistent) | Pre-built offline; zero hosting cost |
| **LLM** | Groq (free tier, e.g., `llama-3.1-8b-instant` / `llama-3.3-70b-versatile`) + Gemini free tier fallback | Rate-limited free tier; keys in `.env` (never committed) |
| **UI** | Streamlit | Flat Design + Bento UI; stateless |
| **Hosting** | Render Free Web Service | **512 MB RAM** max; cold starts on idle |

---

## Phase 0: Setup

- **Goal:** Establish a clean, reproducible Python 3.11 project structure with pinned free-only dependencies and secure environment configuration.
- **Tasks:**
  1. Organize repository folders (`data/`, `docs/`, `src/`, `chroma_db/`, `tests/`).
  2. Create `requirements.txt` with lightweight, free-only packages (`pymupdf`, `fastembed`, `chromadb`, `groq`, `google-generativeai`, `streamlit`, `python-dotenv`, `pytest`).
  3. Create `.env.example` (for `GROQ_API_KEY` and optional `GEMINI_API_KEY`) and `.gitignore` (excluding `.env`, `__pycache__/`, `.venv/`).
  4. Verify all 6 official Union Budget PDFs are present in `data/` (`bs202021.pdf` through `bs2025_26.pdf`).
- **Exit Criteria:** Virtual environment installs cleanly without PyTorch, `.gitignore` protects `.env`, and `streamlit --version` and `import fitz, fastembed, chromadb, groq` succeed.

---

## Phase 1: Load and Clean the Data

- **Goal:** Extract clean, page-accurate text from every official Union Budget PDF while preserving exact file names and 1-indexed page numbers.
- **Tasks:**
  1. Implement `src/ingest/loader.py` using PyMuPDF (`fitz`) to iterate through each PDF in `data/` page by page.
  2. Attach metadata to every extracted page: `file_name`, `page_number` (1-indexed), and `budget_year`.
  3. Clean repetitive headers, footers, page-number artifacts, and broken line wraps while preserving verbatim sentences for exact evidence quotes.
  4. Log page counts and flag any empty or unreadable pages.
- **Exit Criteria:** A deterministic JSONL or in-memory page dump is produced for all 6 PDFs in `data/`, with 100% of non-empty pages retaining accurate `file_name` and `page_number`.

---

## Phase 2: Chunking

- **Goal:** Split cleaned page text into retrieval-friendly overlapping chunks using **Single-Page, Sentence/Paragraph-Aware Chunking** without losing page-level provenance or sentence integrity.
- **Tasks:**
  1. Implement `src/ingest/chunker.py` reading `data/processed/pages.jsonl` and chunking strictly **within each page** (never merging text across pages or files).
  2. Use a **700–900 character target** (~150–200 tokens, well inside `BAAI/bge-small-en-v1.5`'s 512-token limit) with a **1,000-character hard cap**; keep short pages (`< 500` chars) as a single chunk.
  3. Split first on paragraph breaks (`\n\n`), and if a paragraph exceeds the cap, split on **sentence boundaries** (never mid-sentence or mid-figure like `₹10,000 crore`).
  4. Carry **1 trailing sentence** as overlap between consecutive chunks on the same page.
  5. Assign a deterministic `chunk_id` (`{file_name}_p{page_number}_{idx}`), store `char_count` and raw `text` for verbatim quoting, and save to `data/processed/chunks.jsonl`.
- **Exit Criteria:** `data/processed/chunks.jsonl` is generated across all 6 PDFs, every chunk has `chunk_id`, `file_name`, `page_number`, `budget_year`, `char_count`, and `text`, and spot-checking confirms verbatim quotes match the source PDF page.

---

## Phase 3: Embeddings and Vector Database

- **Goal:** Generate ONNX embeddings locally using **FastEmbed (`BAAI/bge-small-en-v1.5`)** and persist a pre-built **ChromaDB** vector index in `data/chroma/` so the online app uses minimal RAM.
- **Tasks:**
  1. Implement `src/ingest/embed_store.py` using `fastembed.TextEmbedding("BAAI/bge-small-en-v1.5")` (384-dim ONNX, no PyTorch, local CPU, no API key).
  2. Read all chunks from `data/processed/chunks.jsonl`, extract/attach `section_heading` metadata alongside `chunk_id`, `file_name`, `page_number`, and `budget_year`.
  3. Batch-embed all chunks and upsert them into a local persistent **ChromaDB** collection (`budget_chunks`) stored at `data/chroma/` with cosine similarity (`hnsw:space: cosine`).
  4. Run a verification search for `"income tax relief for salaried employees"` and inspect the top 5 results (source document, PDF page number, section heading, similarity score, and chunk text preview).
- **Exit Criteria:** `data/chroma/` is persisted on disk, contains all 808 chunks, and the test query returns top-5 results with valid `file_name`, `page_number`, `section_heading`, similarity score, and `text` in under 1 second.

---

## Phase 4: Retrieval

- **Goal:** Implement zero-LLM, metadata-filtered **Conventional RAG** and **Persona-Aware RAG** retrieval against `data/chroma/` (`budget_chunks`), with deterministic `"no_match"` handling.
- **Tasks:**
  1. Define persona retrieval profiles in `src/retrieval/personas.py` for all 6 personas (Farmers, Students, Salaried Employees, Senior Citizens, MSME Owners, Women Entrepreneurs), including domain expansion keywords and 3 closer suggested questions per persona.
  2. Implement `src/retrieval/retriever.py` using cached `FastEmbed` (`BAAI/bge-small-en-v1.5`) and `chromadb.PersistentClient("data/chroma")`:
     - **Metadata Filtering:** Detect explicit fiscal years via regex (e.g., `2025-26`, `2024 interim`, `2023-24`) and apply `where={"budget_year": ...}` in ChromaDB.
     - **Conventional RAG:** Embed the raw user query and retrieve top-5 chunks by cosine similarity (`1 - distance`).
     - **Persona-Aware RAG:** Expand the query with the active persona's keywords, fetch top-10 candidates, and rerank to the top-5 using `0.80 * cosine_similarity + 0.20 * persona_keyword_overlap`.
  3. Enforce a calibrated minimum similarity threshold (`0.70`) and content-term grounding check. When no chunks meet the threshold (or metadata filter yields 0 hits), return `status="no_match"` with `"Sorry I am unable to get the content for this"` and 3 persona-specific suggested questions.
- **Exit Criteria:** Testing 3 representative queries (persona-specific, year-filtered, and out-of-coverage) returns accurate top-5 scores, metadata-filtered hits, and the exact `"no_match"` fallback when nothing matches.

---

## Phase 5: Generation with Groq

- **Goal:** Generate structured, grounded, persona-tailored answers using Groq's free tier (`openai/gpt-oss-20b`, zero local RAM) at `temperature=0.2` and `max_tokens=500`, strictly from retrieved chunks.
- **Tasks:**
  1. Configure `.env` and `.env.example` with `GROQ_MODEL=openai/gpt-oss-20b`, `GROQ_FALLBACK_MODEL=llama-3.1-8b-instant`, `LLM_TEMPERATURE=0.2`, `LLM_MAX_TOKENS=500`, `GEMINI_API_KEY`, and `STATELESS_SESSION=true`.
  2. Implement `src/generation/prompts.py` with the strict grounding system prompt enforcing:
     - Answer only from retrieved budget chunks; say `"Not found in the budget documents"` when nothing matches.
     - Short summary + up to 5 key points (`explanation`, `document_name`, `page_number`, `exact_quote`, `confidence`: `Supported` or `Partly supported`).
     - Closing line: `"What this means for you"` tailored to the active persona.
  3. Implement `src/generation/llm_client.py` integrating the `groq` SDK (`openai/gpt-oss-20b`, `temperature=0.2`, `max_tokens=500`) with fallback to `llama-3.1-8b-instant` / Gemini free tier, short-circuiting `no_match` retrieval results to `"Sorry I am unable to get the content for this"` + 3 suggested questions.
  4. Implement helper generators for **Jargon Buster** and **"Top 3 for you" Budget Impact Card** grounded in retrieved chunks.
- **Exit Criteria:** Groq generates valid, structured JSON responses from retrieved chunks at `temperature=0.2` and `max_tokens=500` with zero local model RAM overhead, and every key point includes a verbatim quote, `document_name`, `page_number`, and confidence label.

---

## Phase 6: Guardrails

- **Goal:** Enforce strict grounding, topic boundaries, neutrality, and prompt-injection resistance using **plain Python rules + the system prompt** (zero extra libraries or paid services).
- **Tasks:**
  1. Implement `src/guardrails/input_guard.py` (pre-retrieval checks):
     - Reject empty, whitespace-only, or overly long inputs (`> 600` chars).
     - Block prompt-injection attempts (e.g., `"ignore your rules"`, `"system prompt"`, `"jailbreak"`).
     - Refuse personal tax calculation, investment, or legal advice requests and point to official portals (`indiabudget.gov.in`, `incometax.gov.in`).
     - Refuse political opinion requests to keep responses strictly neutral.
     - Decline off-topic questions clearly unrelated to the Indian Union Budget.
  2. Implement `src/guardrails/output_guard.py` (post-LLM checks):
     - Verify every cited `document_name`, `page_number`, and `exact_quote` exists in the retrieved chunks.
     - Cross-check numbers/figures in each point against the matching chunk text and enforce valid confidence labels (`Supported` or `Partly supported`).
     - If no verified points remain (or documents do not cover the question), show `"Sorry I am unable to get the content for this"` and suggest 3 persona-specific questions.
     - If only part of the question is covered, preserve verified points and explicitly state which part has no content.
  3. Wire `check_input()` and `verify_output()` around retrieval and Groq generation in `src/generation/llm_client.py`.
- **Exit Criteria:** Pre-retrieval rules block all 5 adversarial/invalid input categories before touching ChromaDB or Groq, and post-LLM checks strip unverified citations, enforce verbatim quotes & confidence labels, and return the exact fallback + 3 suggestions when uncovered.

---

## Phase 7: UI

- **Goal:** Serve the Google Stitch Flat Design + Bento UI ([ui/index.html](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/ui/index.html)) via a lightweight Python HTTP server (`server.py`) connected end-to-end to Phases 4–6, ready for Render's 512 MB free tier.
- **Tasks:**
  1. Implement `server.py` using Python's built-in `ThreadingHTTPServer` (zero extra web-framework RAM overhead) exposing:
     - `GET /` → serves `ui/index.html`
     - `GET /api/health` → health check for Render
     - `GET /api/documents` → lists the 6 official Union Budget PDFs
     - `POST /api/ask` → runs Phase 6 `check_input()`, Phase 4 `retrieve()`, Phase 5 Groq generation (`openai/gpt-oss-20b`), and Phase 6 `verify_output()` (plus `conventional` mode when Compare Mode is enabled)
     - `POST /api/jargon` → runs `explain_jargon()`
     - `POST /api/impact` → runs `generate_impact_card()` for `"Top 3 for you"`
  2. Connect `ui/index.html` (preserving the exact Stitch Flat Design & Bento tokens) to these endpoints:
     - 6 Persona Cards, Search Box + 4 Example Questions, Answer Card with `"What this means for you"`, up to 5 Evidence Cards (`document_name`, `page_number`, `exact_quote`, confidence pill), Compare Mode toggle, Jargon Buster, `"Top 3 for you"` card, and `"Sorry I am unable to get the content for this"` + 3 clickable suggested questions when nothing matches.
     - Keep the existing Comparison & Analytics tab and Document Library tab accessible via the header navigation.
  3. Warm-cache the FastEmbed ONNX model and ChromaDB client at server startup so queries complete in `< 5s`.
- **Exit Criteria:** `server.py` serves `ui/index.html`, all API routes return valid Phase 6-verified JSON, Compare Mode renders side-by-side results, no-match queries show the exact fallback + 3 suggestions, and peak RAM stays under 512 MB.

---

## Phase 8: Testing

- **Goal:** Validate accuracy, citation integrity, guardrails, and latency across a 20-question evaluation suite.
- **Tasks:**
  1. Create `tests/test_eval_20.py` containing **20 test questions** covering all 6 personas, partial-coverage queries, out-of-coverage queries, off-topic queries, tax/legal advice refusals, and prompt-injection attempts.
  2. Assert that every supported answer has valid `file_name` and `page_number` citations matching `chroma_db/` chunks and verbatim quotes.
  3. Measure warm response latency (`< 5s`) and peak process memory (`< 512 MB`).
- **Exit Criteria:** All 20 test questions pass, 100% of supported answers have verified page citations, guardrails block all adversarial inputs, and warm latency is under 5 seconds.

---

## Phase 9: Deploy on Render

- **Goal:** Deploy the application on Render's free web service within the 512 MB RAM limit and verify live public access.
- **Tasks:**
  1. Commit the pre-built `data/chroma/` vector store and `data/processed/` files to Git so the live Render app never rebuilds the index or runs PDF ingestion.
  2. Keep `requirements.txt` slim (`fastembed`, `chromadb`, `groq`, `python-dotenv` — no PyTorch, no Streamlit) so installation and runtime stay well under 512 MB RAM.
  3. Configure `server.py` to bind `0.0.0.0:$PORT` immediately on startup and lazy-load FastEmbed + ChromaDB on the first request (`@lru_cache`).
  4. Add `render.yaml` with `buildCommand: pip install -r requirements.txt`, `startCommand: python server.py`, `healthCheckPath: /api/health`, and `plan: free`.
  5. Set `GROQ_API_KEY` (secret) and model/session environment variables in Render's dashboard (never in Git).
  6. Verify live public URL, memory usage under 512 MB, and `< 5s` warm response time across sample persona queries.
- **Exit Criteria:** App is live on a public Render URL, binds `$PORT` immediately, uses committed `data/chroma/` as-is within the 512 MB limit, and serves page-cited responses in under 5 seconds once warm.
