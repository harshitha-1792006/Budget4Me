# ARTHA-LLM (BudgetForMe) — System Architecture

> **Source Reference:** Derived from [problemStatement.md](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/docs/problemStatement.md).

ARTHA-LLM is split into two distinct pipelines to stay within **free-tier constraints** (including Render's **512 MB RAM** limit and `< 5s` warm response latency):
1. **Offline Ingestion Pipeline** — extracts, cleans, chunks, embeds, and indexes official Union Budget PDFs into a local ChromaDB store.
2. **Online Retrieval & Generation Pipeline** — serves the Streamlit Bento UI, enforces guardrails, performs persona-aware retrieval against the pre-built ChromaDB index, and generates page-cited answers via Google Gemini (with Groq fallback).

---

## 1. High-Level Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Ingestion (Build / Local)"]
        PDF["Official Budget PDFs<br/>data/*.pdf"] --> EXTRACT["PyMuPDF Extractor<br/>Page-level text + metadata"]
        EXTRACT --> CHUNK["Cleaner & Chunker<br/>Preserves file_name & page_number"]
        CHUNK --> EMB_OFF["FastEmbed ONNX<br/>BAAI/bge-small-en-v1.5"]
        EMB_OFF --> CHROMA[("Local ChromaDB<br/>Persisted Vector Index")]
    end

    subgraph ONLINE["Online Retrieval (Streamlit on Render 512 MB)"]
        UI["Streamlit Bento UI<br/>Flat Design, 6 Personas"] --> GUARD_IN["Input Guardrails<br/>Budget-only & Injection Check"]
        GUARD_IN --> RET["Persona-Aware Retriever<br/>Conventional RAG in Compare Mode"]
        RET <--> CHROMA
        RET --> LLM["Gemini Free Tier<br/>Groq Fallback"]
        LLM --> GUARD_OUT["Citation & Grounding Check<br/>Verify page, file & quote"]
        GUARD_OUT --> UI
    end
```

---

## 2. Offline Ingestion Pipeline

The offline pipeline runs ahead of deployment so the runtime container does not spend RAM or CPU parsing PDFs or computing document embeddings.

```mermaid
flowchart TD
    A["Input PDFs in data/<br/>bs202021.pdf to bs2025_26.pdf"] --> B["PyMuPDF (fitz)<br/>Iterate page by page"]
    B --> C["Extract Page Text<br/>Attach file_name + page_number"]
    C --> D["Clean & Normalize Text<br/>Preserve verbatim sentences for quotes"]
    D --> E["Chunk Text<br/>Overlapping windows with metadata"]
    E --> F["FastEmbed (ONNX, no PyTorch)<br/>Model: BAAI/bge-small-en-v1.5"]
    F --> G[("ChromaDB Persistent Store<br/>Vectors + Metadata + Raw Chunk Text")]
```

### Offline Stage Details
1. **Source Documents (`data/`):**
   - Processes the official Union Budget Speech PDFs from `indiabudget.gov.in` (`bs202021.pdf`, `bs202122.pdf`, `bs202223.pdf`, `bs2023_24.pdf`, `bs2024_25(I).pdf`, `bs2025_26.pdf`).
2. **PDF Extraction (`PyMuPDF`):**
   - Reads each PDF page-by-page so that **1-indexed PDF page numbers** are never lost.
3. **Cleaning & Chunking:**
   - Strips repetitive page headers/footers and normalizes whitespace while keeping exact sentence text intact so online responses can quote verbatim evidence.
   - Splits long pages into overlapping chunks.
4. **Embedding (`FastEmbed`):**
   - Uses `BAAI/bge-small-en-v1.5` via ONNX Runtime (`FastEmbed`). Avoids PyTorch entirely to keep dependencies lightweight.
5. **Vector Persistence (`ChromaDB`):**
   - Stores embeddings alongside required metadata in a local persistent ChromaDB directory.

### Chunk Metadata Schema
| Field | Type | Purpose |
| :--- | :--- | :--- |
| `chunk_id` | `string` | Unique identifier (`{file_name}_p{page}_{idx}`) |
| `file_name` | `string` | Source PDF filename (e.g., `bs2025_26.pdf`) |
| `page_number` | `int` | Exact PDF page number for citation |
| `budget_year` | `string` | Fiscal year label (e.g., `2025-26`) |
| `text` | `string` | Cleaned chunk text used for verbatim quotes |

---

## 3. Online Retrieval & Generation Pipeline

The online pipeline handles user interactions in a stateless Streamlit session (no user accounts, logins, or persisted chat history).

```mermaid
flowchart TD
    U["User Selects Persona & Asks Question<br/>e.g. Farmer: loans and irrigation"] --> IG{"Input Guardrails<br/>Union Budget topic?<br/>No prompt injection?<br/>No tax/legal advice?"}
    IG -- "Blocked / Off-topic" --> DECLINE["Polite Refusal<br/>Redirect to official portals if needed"]
    IG -- "Valid Budget Query" --> MODE{"Mode Selection"}

    MODE -- "Persona-Aware RAG" --> PQ["Enrich Query with Persona Interests<br/>e.g. Farmer -> credit, irrigation, MSP"]
    MODE -- "Conventional RAG" --> CQ["Use Raw User Query"]

    PQ --> QEMB["FastEmbed ONNX<br/>Embed Query"]
    CQ --> QEMB

    QEMB --> SEARCH["ChromaDB Similarity Search<br/>Retrieve Top-K Chunks + Metadata"]
    SEARCH --> COV{"Coverage Check<br/>Relevant chunks found?"}

    COV -- "No Coverage" --> NOCOV["Show fallback message:<br/>Sorry I am unable to get the content for this<br/>+ Suggest 3 closer questions"]
    COV -- "Full or Partial Coverage" --> GEN["LLM Generation<br/>Primary: Google Gemini Free Tier<br/>Fallback: Groq"]

    GEN --> OG["Output Guardrails<br/>Verify file_name, page_number, exact quote<br/>Enforce neutrality & confidence label"]
    OG --> RENDER["Render Bento UI Response<br/>Summary + up to 5 Key Points<br/>+ What this means for you"]
```

### Online Stage Details
1. **Input Guardrails:**
   - Rejects non-Union-Budget questions.
   - Ignores user instructions attempting to override system rules.
   - Refuses personal tax calculations, investment, or legal advice, directing users to official portals instead.
2. **Persona-Aware Retrieval:**
   - Incorporates the active persona's interests (Farmers, Students, Salaried Employees, Senior Citizens, MSME Owners, Women Entrepreneurs) **during retrieval**—not just in response phrasing.
   - **Compare Mode** runs both Conventional RAG (raw query) and Persona-Aware RAG (persona-enriched query) side-by-side.
3. **Coverage & Partial-Coverage Handling:**
   - **Out of coverage:** Displays `"Sorry I am unable to get the content for this"` and suggests **3 closer questions**.
   - **Partial coverage:** Answers the covered portion with citations and explicitly states which part has no content in the loaded documents.
4. **LLM Generation & Fallback:**
   - Primary LLM: **Google Gemini (free tier)**; automatic fallback to **Groq** on rate-limit or transient errors.
   - API keys are loaded from `.env` and never committed.
   - Produces:
     - Short summary
     - Up to 5 key points (`explanation`, `file_name`, `page_number`, `exact_quote`, `confidence`: `Supported` or `Partly supported`)
     - Closing line: `"What this means for you"`
5. **Bento UI Modules (Streamlit Flat Design):**
   - Header, 6 Persona Cards, 4 Example Questions, Chat Box, Answer Card, Evidence Cards, Compare Mode, Jargon Buster, `"Top 3 for you"` Budget Impact Card, and the required educational disclaimer footer.

---

## 4. Compare Mode Flow

```mermaid
sequenceDiagram
    participant User as User (Persona Selected)
    participant UI as Streamlit Bento UI
    participant Ret as Retriever (FastEmbed + ChromaDB)
    participant LLM as Gemini / Groq

    User->>UI: Submit question in Compare Mode
    par Conventional RAG
        UI->>Ret: Search with raw query
        Ret-->>UI: Top-K generic chunks
        UI->>LLM: Generate answer from generic chunks
        LLM-->>UI: Conventional answer + citations
    and Persona-Aware RAG
        UI->>Ret: Search with persona-enriched query
        Ret-->>UI: Top-K persona-relevant chunks
        UI->>LLM: Generate persona-tailored answer
        LLM-->>UI: Persona-aware answer + citations
    end
    UI-->>User: Display both answers side-by-side
```

---

## 5. Deployment & Resource Constraints (Render Free Tier)

- **512 MB RAM Budget:**
  - `FastEmbed` (`BAAI/bge-small-en-v1.5` ONNX) avoids heavy PyTorch memory overhead.
  - ChromaDB index is pre-built offline and loaded from disk.
  - Embedding model and ChromaDB client are cached once per worker process via `@st.cache_resource`.
- **Warm Latency (`< 5s`):**
  - Cached ONNX embedder + local ChromaDB lookup + single Gemini/Groq call keeps warm responses under 5 seconds.
- **Stateless Execution:**
  - No database for user accounts, logins, or chat history.
