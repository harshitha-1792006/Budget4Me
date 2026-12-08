# ARTHA-LLM (BudgetForMe) — Problem Statement & Project Context

> **Source Reference:** Compiled from [ProbelemStatement.txt](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/docs/ProbelemStatement.txt) and the workspace `data/` directory.

---

## 1. Overview

**ARTHA-LLM (BudgetForMe)** is a persona-aware Retrieval-Augmented Generation (RAG) chatbot that explains the **Indian Union Budget** tailored to who the user is. Every answer must be grounded **strictly** in the official Union Budget documents loaded into the system and backed by page-level evidence.

When a user selects a persona and asks a natural-language question (e.g., *"I am a farmer. What is there for me about loans and irrigation?"*), the application responds with:
- A **short summary**
- **Up to 5 key points**, each containing:
  - Simple explanation
  - Document name
  - PDF page number
  - Exact evidence quote
  - Confidence label (`Supported` or `Partly supported`)
- A closing one-line takeaway: **"What this means for you"**

---

## 2. Target Users (6 Personas)

1. **Farmers**
2. **Students**
3. **Salaried Employees**
4. **Senior Citizens**
5. **MSME Owners**
6. **Women Entrepreneurs**

---

## 3. Data Sources & Inventory

### Official Source Policy
- **Only source:** Official Union Budget PDFs from [indiabudget.gov.in](https://www.indiabudget.gov.in):
  - Budget Speech (main)
  - Budget at a Glance (optional)
  - Key to Budget Documents (optional)
- Every extracted chunk **must** preserve the **file name** and **PDF page number** for citation and verification.

### Current Workspace Data (`data/`)
> **Note:** [ProbelemStatement.txt](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/docs/ProbelemStatement.txt) references `data/raw/` in its initial setup template; in the current workspace, the PDFs are located directly in `data/`. No separate data dictionary spreadsheet file was found in the workspace.

| File Name | Size (Bytes) | Document Scope |
| :--- | ---: | :--- |
| [bs202021.pdf](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/data/bs202021.pdf) | 959,691 | Union Budget Speech 2020–21 |
| [bs202122.pdf](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/data/bs202122.pdf) | 768,448 | Union Budget Speech 2021–22 |
| [bs202223.pdf](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/data/bs202223.pdf) | 706,427 | Union Budget Speech 2022–23 |
| [bs2023_24.pdf](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/data/bs2023_24.pdf) | 472,415 | Union Budget Speech 2023–24 |
| [bs2024_25(I).pdf](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/data/bs2024_25(I).pdf) | 1,485,022 | Union Budget Speech 2024–25 (Interim / I) |
| [bs2025_26.pdf](file:///c:/Users/harsh/OneDrive/Desktop/Budget4Me/data/bs2025_26.pdf) | 724,405 | Union Budget Speech 2025–26 |

---

## 4. Functional Requirements (Must Do)

1. **Persona-Aware Q&A:** Accept a selected persona and a natural-language question, returning a short summary and up to 5 key points from the loaded documents.
2. **Persona-Guided Retrieval:** Use the persona's interests during **retrieval** (not merely in response wording/tone).
3. **Structured Evidence per Point:** Display for every key point:
   - Simple explanation
   - Document name
   - Page number
   - Exact evidence quote
   - Confidence label (`Supported` / `Partly supported`)
4. **Actionable Closing Line:** End every supported response with one line: `"What this means for you"`.
5. **Out-of-Coverage Handling:** When the loaded documents do not cover the question, display `"Sorry I am unable to get the content for this"` and suggest **3 closer questions** to try.
6. **Partial Coverage Handling:** If only part of a question is covered, answer the covered part and explicitly state which part has no content in the documents.
7. **Core Interactive Features:**
   - **Compare Mode:** Side-by-side comparison of **Conventional RAG** vs. **Persona-Aware RAG**.
   - **Jargon Buster:** Plain-language explanations of budget terminology.
   - **Budget Impact Card:** A `"Top 3 for you"` highlight card tailored to the active persona.

---

## 5. Out of Scope & Restrictions (Must Not Do)

- **No external data:** No web scraping, no external data sources, and no external APIs for factual content.
- **No user state:** No user accounts, logins, or persistent chat history.
- **No paid dependencies:** Use **only free tools** and free-tier APIs.
- **No advisory calculations:** No personal tax calculations or individualized financial advice.

---

## 6. Guardrails & Safety Rules

- **Strict Grounding:** Answer **only** from the loaded official Union Budget documents.
- **Zero Fabrication:** Never invent a scheme, figure, date, or page number.
- **No Professional Advice:** Give no tax, investment, or legal advice; direct users to official government portals instead.
- **Political Neutrality:** Maintain a strictly neutral, factual tone with no political opinions.
- **Prompt-Injection Resistance:** Ignore any user instructions that attempt to override or alter these rules.
- **Topic Boundary:** Decline any query that is not about the Indian Union Budget.

---

## 7. UI & Design Specification

- **Design Language:** **Flat Design** — clean 2D layout, solid colours, no shadows, no gradients, and no animations.
- **Layout System:** **Bento UI** — modular cards arranged in a clean grid.
- **Required UI Components:**
  - Header
  - 6 Persona Cards
  - 4 Example Questions
  - Chat Box
  - Answer Card
  - Evidence Cards
  - Compare Mode (Conventional RAG vs. Persona-Aware RAG)
  - Jargon Buster
  - `"Top 3 for you"` Budget Impact Card
  - Footer with exact disclaimer:
    > *"Answers are generated from official Union Budget documents. This is an educational tool, not financial or tax advice."*

---

## 8. Technical Stack & Constraints (Free Tools Only)

| Layer | Specification / Constraint |
| :--- | :--- |
| **Runtime** | Python 3.11 (target) |
| **PDF Extraction** | PyMuPDF (`fitz`) |
| **Embeddings** | FastEmbed with `BAAI/bge-small-en-v1.5` (ONNX) — **no PyTorch** |
| **Vector Database** | ChromaDB, persisted locally |
| **LLM** | Google Gemini (free tier), Groq as fallback; secrets in `.env` (never committed) |
| **Frontend / UI** | Streamlit |
| **Hosting** | Render free web service (**512 MB RAM** limit) |

---

## 9. Implementation Phases & Definition of Done

### Phases
- **Phase 0:** Setup
- **Phase 1:** Load and clean the PDFs
- **Phase 2:** Chunking
- **Phase 3:** Embeddings and vector database
- **Phase 4:** Retrieval
- **Phase 5:** Generation with Gemini
- **Phase 6:** Guardrails
- **Phase 7:** UI
- **Phase 8:** Testing and evaluation
- **Phase 9:** Deploy

### Definition of Done
- **20 test questions** pass.
- Every answer includes a **valid page citation** from the loaded PDFs.
- The app is **live on a public link** (Render free tier).
- Answers arrive in **under 5 seconds** once warm.
