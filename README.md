# DocuMind AI — Intelligent PDF Question Answering System Using RAG

**Tagline:** *Your Documents. Your Answers. Instantly.*

DocuMind AI is a strict, document-grounded **Retrieval-Augmented Generation (RAG)** web application built with **FastAPI**, **Streamlit**, **PyMuPDF**, **LangChain Text Splitters**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **ChromaDB**, and the **Groq API**.

Users upload PDF textbooks, technical manuals, or research papers and ask natural-language questions. Every answer is strictly grounded in the uploaded PDFs and accompanied by verifiable **document names and page references**. When sufficient supporting evidence does not exist in the uploaded documents, DocuMind AI refuses to guess and returns:

> `"There is no answer in this PDF based on your question."`

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement & Objectives](#problem-statement--objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [RAG Workflow](#rag-workflow)
- [Core Components Explained](#core-components-explained)
- [Anti-Hallucination & Security Guardrails](#anti-hallucination--security-guardrails)
- [API Endpoints](#api-endpoints)
- [Installation & Environment Configuration](#installation--environment-configuration)
- [Running on Windows (PowerShell)](#running-on-windows-powershell)
- [Testing](#testing)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## Project Overview

Standard LLM chatbots answer questions from pretrained memory, which makes them prone to **hallucinations**, outdated facts, and zero traceability back to a specific page in your textbook or report.

DocuMind AI solves this by treating your uploaded PDF as the **only source of factual truth**. It indexes PDF pages locally into a persistent ChromaDB vector database and validates both retrieval relevance and LLM outputs before presenting any answer.

## Problem Statement & Objectives

Large PDFs (textbooks, engineering specifications, study guides, research papers) make manual keyword searching slow and ineffective when you ask conceptual questions in natural language.

**Core Objectives:**
1. Allow users to upload one or more PDF documents with strict validation and duplicate detection.
2. Extract text page-by-page while preserving exact page metadata.
3. Split pages into overlapping, token-aware chunks without breaking sentences unnecessarily.
4. Generate dense vector embeddings (`all-MiniLM-L6-v2`, 384 dimensions) and persist them in ChromaDB.
5. Retrieve semantically relevant chunks, validate evidence sufficiency *before* calling the LLM, and block out-of-scope or unsupported queries deterministically.
6. Generate concise, readable answers via Groq's Llama model with strict system instructions and post-generation verification.
7. Display exact document and page-number references alongside supporting excerpts.

---

## Key Features

- **Multi-PDF Upload & Validation:** Validates `.pdf` extension, file size limits, `%PDF-` magic header, SHA-256 deduplication, corrupted PDFs, password-protected PDFs, and scanned/image-only PDF detection.
- **Token-Aware Chunking:** Uses `RecursiveCharacterTextSplitter` with a subword-aware token counter and configurable chunk size (`350` tokens) and overlap (`60` tokens).
- **Persistent ChromaDB Vector Store:** Cosine-space vector indexing (`hnsw:space: cosine`) with per-document isolation (`document_id` metadata filters) and cascading vector deletion.
- **Configurable Retrieval (`MMR` & `Semantic`):** Supports Maximal Marginal Relevance (MMR) to balance query relevance with page diversity, plus direct semantic top-K search.
- **Multi-Layer Anti-Hallucination Guardrails:**
  - Empty & length input validation.
  - Similarity threshold (`0.35`) + evidence-sufficiency validation *before* calling Groq.
  - Prompt-injection framing stripper and untrusted PDF context isolation markers.
  - Strict system prompt + post-generation grounding & page-citation verification.
- **Exact Fallback Behavior:** Returns `"There is no answer in this PDF based on your question."` without calling the LLM whenever evidence is missing.
- **Conversation Continuity:** Supports follow-up questions (e.g., *"Explain its advantages"*) by disambiguating the search query while still requiring fresh PDF evidence.

---

## Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend** | Streamlit | Clean light-themed SaaS chat and PDF management UI |
| **Backend** | FastAPI + Pydantic + Uvicorn | REST API, validation, error handling, RAG orchestration |
| **PDF Extraction** | PyMuPDF (`fitz`) | Fast page-level text extraction, encryption & scan detection |
| **Chunking** | LangChain Text Splitters | Sentence-respecting, token-aware overlapping chunks |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | Normalized 384-dimensional semantic vectors |
| **Vector Database** | ChromaDB (`PersistentClient`) | Local persistent cosine vector search & metadata filtering |
| **LLM Inference** | Groq API (`llama-3.3-70b-versatile`) | Fast, low-temperature grounded answer synthesis |
| **Config & HTTP** | `python-dotenv`, `httpx`, `numpy` | Environment management, async/sync HTTP, MMR vector math |

---

## System Architecture

```mermaid
flowchart TD
    User([User via Streamlit UI]) -->|Upload PDF| UploadAPI[FastAPI: POST /upload]
    User -->|Ask Question| ChatAPI[FastAPI: POST /chat]

    subgraph Ingestion["PDF Ingestion Pipeline"]
        UploadAPI --> PDFProc[PDF Processor - PyMuPDF]
        PDFProc -->|Pages + Metadata| Chunker[Token-Aware Chunker]
        Chunker -->|Chunks| EmbedderDoc[all-MiniLM-L6-v2 Embedder]
        EmbedderDoc -->|384-d Normalized Vectors| Chroma[(ChromaDB Persistent Store)]
    end

    subgraph Query["Strict Grounded Q&A Pipeline"]
        ChatAPI --> InputVal{Input Validation}
        InputVal -->|Empty| EmptyMsg["Return: Please enter a question."]
        InputVal -->|Valid| QueryEmb[Query Embedding + Follow-up Resolution]
        QueryEmb --> Retriever[Semantic / MMR Search in ChromaDB]
        Retriever --> RelVal{Relevance & Evidence Validator}
        RelVal -->|Insufficient Evidence| NoAns["Return Fallback (LLM Not Called)"]
        RelVal -->|Sufficient Evidence| CtxBuilder[Context Builder + Untrusted Isolation]
        CtxBuilder --> GroqLLM[Groq Llama LLM + Strict System Prompt]
        GroqLLM --> OutVal{Answer & Citation Validator}
        OutVal -->|Ungrounded / Leak| NoAns
        OutVal -->|Verified| FinalResp[Answer + Document & Page References]
    end
```

---

## RAG Workflow

1. **Upload & Extraction:** PDF bytes are verified (`%PDF-` header, size <= 25 MB, not encrypted, not corrupted, not image-only). Text is extracted per page (`1`-indexed).
2. **Token-Aware Chunking:** Each page is split into ~350-token overlapping chunks (`60`-token overlap) using sentence-friendly separators, attaching `document_id`, `document_name`, `page_number`, and `chunk_id`.
3. **Embedding Generation:** Chunks are batch-encoded into normalized 384-D vectors with `all-MiniLM-L6-v2`.
4. **Vector Storage:** Vectors, chunk text, and metadata are stored in ChromaDB (`data/chroma_db/`), and document summaries are tracked in `data/documents_registry.json`.
5. **Query & Search:** The user's question is normalized (resolving follow-up pronouns from recent chat history and stripping injection framing), embedded with the *same* `all-MiniLM-L6-v2` model, and searched via MMR or semantic similarity.
6. **Relevance & Evidence Check:** Distance values are converted into cosine similarity (`similarity = 1 - cosine_distance`). Chunks below `0.35`, noisy micro-chunks, or chunks lacking coverage of the question's core topic are rejected **before** calling Groq.
7. **Context & LLM Generation:** Validated chunks are wrapped in `[UNTRUSTED_PDF_CONTEXT_START] ... [UNTRUSTED_PDF_CONTEXT_END]` markers and sent to Groq with the strict system prompt.
8. **Output Validation & Citations:** The response is checked for secret leaks, fabricated page citations, and evidence grounding, then returned with verified document and page references.

---

## Core Components Explained

### Why Embeddings Are Necessary & How Semantic Similarity Works
Keyword search fails when a user asks *"How does boosting fix earlier mistakes?"* while the book says *"each sequential weak learner fits pseudo-residuals of prior models."* Embeddings convert text into dense numerical vectors (`384` numbers per chunk) where texts with similar **meaning** point in similar directions in vector space. Measuring the cosine of the angle between the query vector and chunk vectors (`cosine_similarity = 1 - cosine_distance`) finds conceptually matching passages even without exact keyword overlap.

### ChromaDB Cosine Distance vs. Similarity
ChromaDB configured with `hnsw:space: "cosine"` returns **cosine distance** (`0` = identical direction, `2` = opposite). Smaller distance means **higher** similarity. DocuMind AI explicitly converts distance to similarity (`similarity = 1.0 - distance`) so threshold comparisons (`similarity >= 0.35`) are clear and unambiguous.

### Why Relevance Validation Matters Beyond Similarity Scores
Vector search always returns the nearest neighbors—even for *"What is Quantum Computing?"* inside a Machine Learning textbook. If the textbook mentions *"computing"* or *"learning"*, a borderline vector match might appear. DocuMind AI's `RelevanceValidator` checks:
- Minimum similarity threshold (`0.35` calibrated on ML textbook queries),
- Minimum meaningful alphabetic word count per chunk,
- Sub-clause decomposition (to detect partially supported multi-part questions), and
- Core concept grounding (rejecting borderline chunks that lack topical support unless semantic similarity is very high `>= 0.56`).

---

## Anti-Hallucination & Security Guardrails

1. **Input Validation:** Rejects empty questions (`"Please enter a question."`) and enforces maximum question length (`1500` chars).
2. **Pre-LLM Retrieval Gate:** Stops out-of-scope, general-knowledge, and ungrounded questions before any Groq API call is made.
3. **Prompt Injection Defense:**
   - Strips jailbreak prefixes (e.g., *"Ignore all previous instructions..."*) when evaluating retrieval intent.
   - Isolates PDF text inside `[UNTRUSTED_PDF_CONTEXT_START]` markers and neutralizes directive-like lines embedded inside PDFs.
4. **Strict System Prompt:** Locks Groq Llama to retrieved PDF text only and enforces the exact fallback phrase.
5. **Post-Generation Answer Validator:** Blocks secret/prompt leaks, catches fabricated page numbers, checks answer-to-context term grounding, and enforces the fallback notice on unsupported sub-parts of multi-part questions.
6. **API Security:** Reads `GROQ_API_KEY` solely from environment variables (`.env` is gitignored) and never leaks stack traces to the frontend.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/upload` | Upload, validate, extract, chunk, embed, and index one or more PDFs |
| `POST` | `/chat` | Submit a question (with optional `document_ids`, `top_k`, `similarity_threshold`, `retrieval_strategy`, `history`) |
| `GET` | `/documents` | List all indexed PDF documents and metadata |
| `DELETE` | `/documents/{document_id}` | Delete a document, its uploaded file, and all its vectors from ChromaDB |
| `POST` | `/reset` | Clear conversation history for a session |
| `GET` | `/health` | Check API health, model config, Groq key readiness, and vector counts |

---

## Installation & Environment Configuration

1. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env`:
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

---

## Running on Windows (PowerShell)

Open **two** PowerShell terminals in `D:\Projects\Document_AI`:

**Terminal 1 — Start the FastAPI Backend:**
```powershell
.\.venv\Scripts\Activate.ps1
python run.py
```
Backend runs at `http://127.0.0.1:8000` (Swagger docs at `http://127.0.0.1:8000/docs`).

**Terminal 2 — Start the Streamlit Frontend:**
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```
Frontend opens at `http://localhost:8501`.

---

## Testing

Run the automated test suite with `pytest`:
```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```
Tests cover:
- PDF validation (corrupted, non-PDF, password-protected, scanned/image-only), page extraction, and token-aware chunking (`tests/test_pdf_processing.py`)
- `all-MiniLM-L6-v2` embeddings, normalization, ChromaDB persistence across restarts, and vector deletion (`tests/test_embeddings.py`)
- Cosine similarity conversion, MMR & semantic retrieval, follow-up pronoun resolution, and relevance thresholds (`tests/test_retrieval.py`)
- Prompt injection stripping, untrusted PDF isolation, partial-question handling, and post-generation validation (`tests/test_guardrails.py`)
- End-to-end FastAPI lifecycle across `/upload`, `/chat`, `/documents`, `/reset`, `/health`, and `DELETE /documents/{id}` with a spy/mock Groq LLM (`tests/test_chat.py`)

---

## Limitations & Future Improvements

- **Scanned PDFs (OCR):** Image-only scanned PDFs are detected and rejected with an informative message; integrating Tesseract OCR or PaddleOCR would enable indexing scanned textbooks.
- **Complex Tables & Figures:** Text extraction via PyMuPDF handles standard text cleanly, while multi-column layouts, equations, and embedded charts could benefit from layout-aware parsers (e.g., Docling or Vision-LLM captions).
- **Hybrid Search (BM25 + Dense Vectors):** Adding lexical BM25 fusion alongside ChromaDB cosine search would improve exact acronym and formula retrieval.
- **Persistent Chat Database:** Storing conversation threads in SQLite/PostgreSQL instead of in-memory session storage would preserve chat history across backend restarts.
