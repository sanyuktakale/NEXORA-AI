# NEXORA AI

**Your Personal AI Knowledge Workspace**

NEXORA AI is a beginner-friendly Python and Streamlit project designed to become a personal knowledge workspace where you can organize notes and documents and query them using AI in future cycles.

> **Current status (Cycle 14):** Streamlit dashboard, scrypt + HMAC-SHA256 user authentication and session gating (`services/auth_service.py`), per-user SQLite & ChromaDB data isolation (`workspaces`, `notes`, `documents`, `document_pages`), 7-section sidebar navigation, Notes CRUD, safe PDF/TXT document uploads (`data/documents/`), page-by-page PDF text extraction (`pypdf`), overlapping text chunking, local `sentence-transformers` embeddings (`all-MiniLM-L6-v2`), persistent ChromaDB vector storage (`chroma_db/`), standalone **Semantic Search**, document-grounded **Ask My Documents** RAG Q&A with verified chunk citations, general Gemini **AI Chat**, **Voice Assistant** powered by Gnani Prisma STT, **AI Productivity Tools**, and the **Controlled AI Agent** are active. OCR for scanned PDFs remains scheduled for future cycles.

## Purpose

The goal of NEXORA AI is to build a clean, modular personal knowledge assistant step by step:

1. Start with a solid Git workflow and reproducible Python environment (Cycle 1).
2. Establish a clean, modular Python and Streamlit architecture with separated UI, service, config, and storage layers (Cycle 2).
3. Build the Streamlit dashboard and workspace navigation (`Home`, `AI Chat`, `My Documents`, `Notes`, `Ask My Documents`, `Voice Assistant`, `AI Tools`) with clean placeholder views (Cycle 3).
4. Add persistent local SQLite database initialization and workspace metadata storage in `data/nexora.db` (Cycle 4).
5. Implement Notes CRUD and safe PDF/TXT document upload, validation, and local storage under `data/documents/` (Cycle 5).
6. Connect the Gemini-powered AI Chat assistant via the official `google-genai` SDK (Cycle 6).
7. Add page-by-page PDF text extraction (`pypdf`), whitespace normalization, status/error tracking, and per-page persistence in SQLite (Cycle 7).
8. Add configurable overlapping chunking (`TextChunker`), local Sentence Transformer embeddings (`all-MiniLM-L6-v2`), and persistent ChromaDB vector storage (`chroma_db/`) (Cycle 8).
9. Add the Retrieval-Augmented Generation pipeline (`RAGService`) connecting query embeddings, ChromaDB top-k similarity retrieval, and grounded Gemini answers with separate source citations in **Ask My Documents** (Cycle 9).
10. Add standalone **Semantic Search** (`SemanticSearchService`) over indexed ChromaDB chunks, verified RAG citation checks, relevance score explanations, and original document/page inspection (Cycle 10).
11. Integrate **Voice Assistant** via Gnani Prisma REST STT (`SpeechService`) with audio validation, editable transcription review, Gemini Chat / RAG routing, and text-input fallback (Cycle 11).
12. Add the **AI Productivity Tools** suite (`AIToolsService`) reusing the shared Gemini `AIService` client for Text Summarizer, Email Generator, Grammar & Writing Improver, Action-Item Extractor, Meeting Notes Generator, and Content Rewriter (Cycle 12).
13. Add a **Controlled AI Agent** (`AgentService`) capable of selecting from an explicit allowlist of safe internal tools (`summarize_text`, `improve_grammar`, `extract_action_items`, `search_documents`) with strict schema validation, per-request call limits, and prompt-injection sanitization (Cycle 13).
14. Add user authentication (`AuthService`), salted `scrypt` password hashing, HMAC-SHA256 DB session validation, unauthenticated access gating, safe pre-authentication SQLite migration (quarantining legacy `user_id IS NULL` records), and per-user SQLite/file/ChromaDB data isolation (Cycle 14).
15. Gradually add OCR for scanned PDFs in a later cycle.

## Planned Features (Future Cycles)

These features are planned for upcoming development cycles and are **not** active yet:

- Personal document and note ingestion (OCR for scanned PDFs pending)
- Multi-format note indexing into ChromaDB and hybrid search enhancements

## Tech Stack

**Active in Cycle 1–14:**
- **Language:** Python 3.11+ (Python 3.12 recommended)
- **UI Framework:** Streamlit (`streamlit>=1.40.0,<2.0.0`)
- **Authentication & Isolation:** Stdlib OpenSSL `hashlib.scrypt` password hashing, `HMAC-SHA256` server-side sessions (`user_sessions`), access gating, and user-scoped SQLite/ChromaDB retrieval (`services/auth_service.py`)
- **AI / LLM:** Google GenAI Python SDK (`google-genai>=1.0.0,<2.0.0`) using Gemini (`gemini-2.5-flash` default)
- **Controlled AI Agent:** Pure-Python `AgentService` (`services/agent_service.py`) with allowlisted tool schemas (`summarize_text`, `improve_grammar`, `extract_action_items`, `search_documents`), strict validation, `3`-call limit, and prompt-injection safeguards
- **AI Productivity Tools:** Pure-Python `AIToolsService` (`services/ai_tools_service.py`) reusing `AIService` with per-tool templates, validation, editable drafts, and copy-ready blocks
- **PDF Processing:** PyPDF (`pypdf>=5.0.0,<7.0.0`) for page-by-page text extraction (text PDFs only; OCR is not supported yet)
- **Embeddings:** Sentence Transformers (`sentence-transformers>=3.0.0,<7.0.0`) using `all-MiniLM-L6-v2` (384-dimensional normalized vectors)
- **Vector Storage & Retrieval:** ChromaDB (`chromadb>=1.0.0,<2.0.0`) persistent local storage (`chroma_db/`, collection `nexora_documents`, cosine similarity retrieval)
- **Semantic Search & Citations:** Standalone `SemanticSearchService` (`services/semantic_search_service.py`) with workspace/document filtering, focused excerpts, original document actions, and verified RAG source citations
- **RAG Orchestration:** Pure-Python `RAGService` (`services/rag_service.py`) combining query embedding, top-k retrieval, context budgeting, and grounded Gemini synthesis
- **Voice / Speech-to-Text:** Gnani Prisma REST STT (`https://api.vachana.ai/stt/v3`, `prisma-v3.0` default) via `requests>=2.31.0,<3.0.0` in `services/speech_service.py`
- **Database:** Python built-in `sqlite3` (`database/sqlite_manager.py`, stored locally in `data/nexora.db`)
- **Configuration:** `python-dotenv` (`python-dotenv>=1.0.0,<2.0.0`) with `.env.example` and `config/settings.py`
- **Testing:** `pytest` (`pytest>=8.0.0,<10.0.0`), Python standard-library `unittest`, and `streamlit.testing.v1.AppTest`

**Planned for Future Cycles:**
- **OCR & Extended Ingestion:** Scanned PDF OCR support and note indexing

## Repository Structure

```text
NEXORA-AI/
├── .env.example              # Template for local environment variables (no secrets)
├── .gitignore                # Excludes .venv, .env, caches, local DBs, data/*, and macOS files
├── CONTRIBUTING.md           # Two-person Git branching and Pull Request workflow
├── LICENSE                   # MIT License
├── README.md                 # Project overview, architecture guide, and macOS setup
├── app.py                    # Main Streamlit entry point and page routing
├── pytest.ini                # Pytest configuration and unit/integration markers
├── requirements.txt          # Minimal bounded Python dependencies
├── assets/                   # Static UI assets (logo, icons, styles)
├── components/               # Reusable Streamlit UI, sidebar navigation, and page views
│   ├── __init__.py
│   ├── layout.py
│   ├── navigation.py
│   └── pages/                # Dedicated view module per workspace navigation section
│       ├── __init__.py
│       ├── ai_agent.py
│       ├── ai_chat.py
│       ├── ai_tools.py
│       ├── ask_documents.py
│       ├── auth.py
│       ├── documents.py
│       ├── home.py
│       ├── notes.py
│       ├── semantic_search.py
│       └── voice_assistant.py
├── config/                   # Centralized environment and path settings
│   ├── __init__.py
│   └── settings.py
├── data/                     # Local workspace data (contents excluded from Git)
├── database/                 # SQLite workspace persistence & ChromaDB vector store
│   ├── __init__.py
│   ├── sqlite_manager.py
│   └── vector_store.py
├── services/                 # Pure-Python business logic & future AI/RAG/speech placeholders
│   ├── __init__.py
│   ├── agent_service.py
│   ├── ai_service.py
│   ├── ai_tools_service.py
│   ├── auth_service.py
│   ├── chunking_service.py
│   ├── document_service.py
│   ├── embedding_service.py
│   ├── indexing_service.py
│   ├── knowledge_service.py
│   ├── notes_service.py
│   ├── pdf_service.py
│   ├── rag_service.py
│   ├── retrieval_helpers.py
│   ├── semantic_search_service.py
│   ├── speech_service.py
│   └── workspace_service.py
├── docs/                     # Evaluation and technical cycle reports
│   └── cycle-16-rag-evaluation-report.md
├── evaluation/               # Cycle 16 RAG evaluation dataset and evaluator harness
│   ├── __init__.py
│   ├── rag_eval_dataset.py
│   └── rag_evaluator.py
├── tests/                    # Automated pytest unit, integration, unittest, and AppTest suite
│   ├── __init__.py
│   ├── conftest.py
│   ├── integration/          # End-to-end workflow integration, RAG eval, & opt-in live tests
│   │   ├── test_live_services.py
│   │   ├── test_rag_evaluation.py
│   │   └── test_workflow_integration.py
│   ├── unit/                 # Modular pytest unit tests (tmp_path & mocks, no paid APIs)
│   │   ├── test_agent_service_unit.py
│   │   ├── test_auth_access_control_unit.py
│   │   ├── test_chromadb_indexing_unit.py
│   │   ├── test_chunking_embedding_unit.py
│   │   ├── test_config_unit.py
│   │   ├── test_database_unit.py
│   │   ├── test_gemini_service_unit.py
│   │   ├── test_pdf_extraction_unit.py
│   │   ├── test_productivity_tools_unit.py
│   │   ├── test_rag_service_unit.py
│   │   ├── test_semantic_search_unit.py
│   │   ├── test_speech_service_unit.py
│   │   └── test_workspace_notes_docs_unit.py
│   ├── integration/          # Opt-in live external API connectivity tests (skipped by default)
│   │   └── test_live_services.py
│   ├── test_ai_agent.py
│   ├── test_ai_chat.py
│   ├── test_ai_tools.py
│   ├── test_architecture.py
│   ├── test_authentication.py
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_embeddings_chromadb.py
│   ├── test_notes_documents.py
│   ├── test_pdf_processing.py
│   ├── test_rag_pipeline.py
│   ├── test_semantic_search.py
│   └── test_speech_voice.py
└── utils/                    # Reusable standard-library helper functions
    ├── __init__.py
    └── helpers.py
```

## Architecture Overview (Cycle 2–14)

NEXORA AI follows a layered, circular-import-free architecture so UI code remains separate from business logic and future storage/AI integrations:

- **`app.py`**: Thin Streamlit entry point that loads settings, initializes `WorkspaceService` and `AuthService`, validates the active session before rendering any private workspace page, initializes per-user `AIService`, `AIToolsService`, `AgentService`, `NotesService`, `DocumentService`, `PDFProcessingService`, `VectorIndexingService`, `RAGService`, `SemanticSearchService`, and `SpeechService`, renders the sidebar/header, and dispatches to the active page view.
- **`config/`**: Loads `.env` safely via `python-dotenv` into an immutable `Settings` dataclass (`get_settings()`), applying safe defaults (including `AUTH_SECRET_KEY`, `AUTH_SESSION_TTL_SECONDS`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RAG_TOP_K`, `SEARCH_TOP_K`, `GNANI_MODEL`, `GNANI_LANGUAGE`, and `GNANI_TIMEOUT_SECONDS`) and masking API/session secrets in summaries/logs.
- **`components/`**: Pure Streamlit presentation modules (`navigation.py`, `layout.py`, and `components/pages/*`) managing authentication gating (`auth.py`), branded sidebar navigation with logout, session-state routing, and dedicated views for `Home`, `AI Chat`, `My Documents`, `Notes`, `Ask My Documents` (separated **Semantic Search** and **RAG Q&A** tabs), `Voice Assistant`, and `AI Tools` (with the **AI Agent** tab).
- **`services/`**: UI-agnostic Python modules (`AuthService`, `WorkspaceService`, `AIService`, `AIToolsService`, `AgentService`, `NotesService`, `DocumentService`, `PDFProcessingService`, `TextChunker`, `EmbeddingService`, `VectorIndexingService`, `SemanticSearchService`, `RAGService`, `SpeechService`, `retrieval_helpers`, plus placeholder `KnowledgeService`). Service modules must not import `streamlit`.
- **`database/`**: `SQLiteManager` (`database/sqlite_manager.py`) manages local SQLite connections (`sqlite3`), schema initialization, workspace persistence, parameterized Notes & Document metadata CRUD, `document_pages` text storage, and indexing metadata; `VectorStoreManager` (`database/vector_store.py`) manages persistent local ChromaDB collections (`nexora_documents`) for storing, listing, counting, querying (`query_similar_chunks()`), and deleting chunk embeddings.
- **`utils/`**: Standard-library helpers (`helpers.py`) shared across layers without introducing circular dependencies.
- **`tests/`**: Automated tests verifying configuration loading, SQLite persistence, import isolation, placeholder interfaces, and Streamlit app rendering (`AppTest`).
- **`assets/` & `data/`**: Dedicated folders for static assets and local runtime data (`data/*` and `*.db*` files are excluded from Git via `.gitignore`, keeping only `.gitkeep`).

## Setup on macOS (Beginner Guide)

### 1. Prerequisites and Installing Modern Python

Make sure you have:
- **macOS Terminal** (open via Spotlight with `Cmd + Space`, type `Terminal`, press Enter)
- **Git** (`git --version`)
- **Python 3.11 or newer** — **Python 3.12 is recommended** for a stable, consistent beginner setup (recent Streamlit releases require Python >=3.11).

Do **not** rely on macOS's old system Python (`/usr/bin/python3`). Install modern Python 3.12 with Homebrew:

```bash
brew install python@3.12
```

Verify which Python interpreter your Terminal uses:

```bash
python3 --version
which python3
```

If `python3 --version` shows a version older than `3.11` (for example, macOS system Python or an older `pyenv` version), use the Homebrew Python 3.12 installation path directly when creating your virtual environment:

- **Apple Silicon Macs (`M1`/`M2`/`M3`/`M4`):** `/opt/homebrew/opt/python@3.12/bin/python3.12` (or `/opt/homebrew/bin/python3.12` if linked)
- **Intel Macs:** `/usr/local/opt/python@3.12/bin/python3.12` (or `/usr/local/bin/python3.12` if linked)

### 2. Clone the Repository and Create a Feature Branch

Our branching model works as follows:
- `main` is reserved for stable releases (and will be established when the first stable release is prepared).
- `develop` is the integration branch.
- Developers must work on feature branches (`feature/<name>-cycle-<nn>-<topic>`), never directly on `develop` or `main`.
- Feature branches must be submitted through Pull Requests targeting `develop`.

Clone the repository, sync `develop`, and create your own feature branch:

```bash
git clone https://github.com/sanyuktakale/NEXORA-AI.git
cd NEXORA-AI
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feature/<name>-cycle-<nn>-<topic>
```

Example feature branch name:

```bash
git switch -c feature/raj-cycle-01-environment
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full two-person Git and Pull Request workflow.

### 3. Create and Activate a Python Virtual Environment

A virtual environment (`.venv`) keeps this project's packages isolated from the rest of your Mac.

Create `.venv` in the project root using Python 3.12 (recommended) or Python 3.11+:

```bash
python3 -m venv .venv
```

If your default `python3` is not Python 3.11+, use your Homebrew Python 3.12 path instead, for example:

```bash
/opt/homebrew/opt/python@3.12/bin/python3.12 -m venv .venv
```

Activate `.venv` in macOS (`zsh` / `bash`):

```bash
source .venv/bin/activate
```

When active, your Terminal prompt will start with `(.venv)`. Verify the virtual environment Python version:

```bash
python --version
```

> **Tip:** To deactivate the environment later, run `deactivate`.

### 4. Upgrade `pip` and Install Dependencies

With `(.venv)` active, always run `pip` through `python -m pip` so packages install into the active virtual environment:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Configure Environment Variables

Copy the example file to create your local `.env`:

```bash
cp .env.example .env
```

`.env` is listed in `.gitignore`, so it stays private on your machine and will not be committed to Git.

To enable **AI Chat** (Cycle 6), generate a Gemini API key in Google AI Studio and add it to your local `.env` file:

```dotenv
GEMINI_API_KEY=your-real-gemini-api-key
# Optional: override the default model if your account uses a different model ID
GEMINI_MODEL=gemini-2.5-flash
```

> **Security:** Never hardcode `GEMINI_API_KEY` or `GNANI_API_KEY` in Python files or commit `.env` to Git.

To enable **Voice Assistant** transcription (Cycle 11), add your Gnani Prisma API key from `app.gnani.ai` to `.env`:

```dotenv
GNANI_API_KEY=your-real-gnani-api-key
# Optional overrides:
GNANI_MODEL=prisma-v3.0
GNANI_LANGUAGE=indic-auto
```

### 6. Start the Streamlit Application

With `(.venv)` still active, start the app:

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) and open it in your browser. Open **AI Chat** from the sidebar, type a question, and use **New Conversation** to reset the active chat session. Press `Ctrl + C` in Terminal to stop the server.

#### PDF Text Extraction (Cycle 7)

In **My Documents**, upload a `.pdf` or `.txt` file (up to `10 MB`) and click **Process Document** on any uploaded PDF to extract its text page by page with `pypdf`:

- Original uploaded PDF files under `data/documents/` are never modified.
- Extracted text preserves 1-based page numbers and normalizes excessive whitespace while keeping paragraph breaks (`\n\n`).
- Reprocessing an unchanged PDF skips redundant extraction automatically using its stored SHA-256 hash.
- **View Extracted Text** displays stored per-page content directly on the document card.
- **Limitations:** Maximum `200` pages per PDF; scanned or image-only PDFs are recorded as `no_text` with a clear notice that OCR is not supported in this cycle; corrupted, empty, or encrypted PDFs are recorded as `failed` without crashing the app.

#### Text Embeddings & ChromaDB Storage (Cycle 8)

Once a PDF reaches `processed` status in **My Documents**, click **Index Vectors** to split its extracted pages into overlapping chunks, compute local embeddings with Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions), and store them persistently in ChromaDB (`chroma_db/`, collection `nexora_documents`):

- **Separation of concerns:** `TextChunker` (`services/chunking_service.py`), `EmbeddingService` (`services/embedding_service.py`), `VectorStoreManager` (`database/vector_store.py`), and `VectorIndexingService` (`services/indexing_service.py`) are cleanly separated from Streamlit UI and PDF extraction.
- **Stable IDs & metadata:** Each chunk uses deterministic ID `<document_uid>_p<page>_c<chunk>` with `document_id`, `document_uid`, `workspace_id`, `page_number`, `chunk_index`, `filename`, `source_hash`, `char_count`, and `embedding_model`.
- **Change detection & cleanup:** Unchanged extracted content skips redundant re-embedding; modified content marks `vector_status = 'stale'` and replaces prior chunks cleanly on re-indexing; **Delete Vectors** or document removal deletes associated ChromaDB vectors.
- **Local resource footprint:** `all-MiniLM-L6-v2` downloads ~`91 MB` of weights into the local Hugging Face cache on first run, encodes smoothly on Apple Silicon / CPU (~384-float normalized vectors), and excludes local `chroma_db/` artifacts from Git.
- **Scope note:** Vector storage and inspection (**View Indexed Chunks**) are active in Cycle 8, and grounded document Q&A (**Ask My Documents**) is active in Cycle 9.

#### Retrieval-Augmented Generation (Cycle 9)

Open **Ask My Documents** from the sidebar to ask questions grounded in your indexed ChromaDB chunks:

- **Scope selection:** Search across all indexed workspace documents or restrict retrieval cleanly to one specific document.
- **Query pipeline:** `RAGService` (`services/rag_service.py`) embeds the question using the same `EmbeddingService` (`all-MiniLM-L6-v2`) used during indexing, retrieves top-k chunks via `VectorStoreManager.query_similar_chunks()`, respects context character (`6,000` chars) and output token (`768` tokens) limits, and synthesizes a grounded answer through `AIService`.
- **Honesty & citations:** Returned `RAGSource` items preserve exact filename, page number, chunk ID, document ID, and similarity score separately from the answer; insufficient evidence returns a clear notice without fabricating citations.
- **Separation:** General **AI Chat** (`components/pages/ai_chat.py`) remains separate for ungrounded general assistance.

#### Semantic Search & Source Citations (Cycle 10)

Open **Ask My Documents -> Semantic Search** to run natural-language similarity searches over indexed ChromaDB chunks without calling Gemini:

- **Indexing requirements & limitations:** Only PDF documents that have been processed (**My Documents -> Process Document**) and vector-indexed (**Index Vectors**) are searchable. Uploaded `.txt` files and scanned/image-only PDFs without OCR (`no_text`) are excluded from vector search.
- **Ranking & relevance scores:** Passages are ranked by cosine similarity (`1 - cosine distance`) in `[-1.0, 1.0]` computed with `all-MiniLM-L6-v2`. Scores indicate relative semantic closeness rather than a percentage or truth guarantee, and queries below the configured minimum cosine similarity threshold return empty results cleanly.
- **Filtering & privacy:** Queries can target the active workspace or restrict to specific document IDs without returning unrelated documents or unretrieved pages.
- **Citations & opening original sources:** Both **Semantic Search** and **RAG Q&A** verify citations against actual retrieved chunks (removing/flagging any unverified `[Source N]` references emitted by the LLM) and allow inspecting the exact extracted page or opening/downloading the original file from `data/documents/`.

#### Voice Assistant via Gnani Prisma STT (Cycle 11)

Open **Voice Assistant** from the sidebar to transcribe voice recordings or uploaded audio files into editable prompts using Gnani Prisma (`https://api.vachana.ai/stt/v3`):

- **Workflow:** Record a short clip (manual push-to-record) or upload an audio file -> click **Transcribe Audio** -> review and correct the transcribed text -> choose **General AI Chat (Gemini)** or **Ask My Documents (RAG)** -> click **Send to AI**.
- **Supported formats & limits:** `WAV`, `MP3`, `OGG`, `FLAC`, `AAC`, and `M4A`, up to **10 MB** and **30 seconds** per synchronous `/stt/v3` request.
- **Supported languages:** `indic-auto` (auto-detect on `prisma-v3.0`), `en-IN`, `hi-IN`, `mr-IN`, `bn-IN`, `gu-IN`, `pa-IN`, `kn-IN`, `te-IN`, `ta-IN`, and `ml-IN`.
- **Fallback & limitations:** A manual text-input fallback is always available even if `GNANI_API_KEY` is missing or Gnani is unreachable. Self-serve Gnani accounts enforce `1` request/sec rate limits and credit quotas; continuous background listening and wake-word detection are not supported.

#### AI Productivity Tools (Cycle 12) & Controlled AI Agent (Cycle 13)

Open **AI Tools** from the sidebar to run single-turn Gemini utilities or the controlled AI Agent without leaving NEXORA:

- **Tools included:** **Text Summarizer**, **Email Generator**, **Grammar & Writing Improver**, **Action-Item Extractor**, **Meeting Notes Generator**, and **Content Rewriter**.
- **Controlled AI Agent (`AI Agent` tab / `services/agent_service.py`):**
  - Selects only from four explicit internal tools (`summarize_text`, `improve_grammar`, `extract_action_items`, `search_documents`) with documented input/output schemas.
  - Validates every model-selected tool name and JSON argument structure in application code (`AgentSecurityError`, `AgentValidationError`).
  - Enforces a configurable maximum tool-call limit per request (`3` by default, `AgentLimitError`) and supports confirmation gates for future consequential actions.
  - Wraps and sanitizes retrieved document excerpts inside `<untrusted_document_data>` delimiters to neutralize prompt-injection attempts and never lets document text override system instructions or permissions.
  - Displays live tool execution progress and step-by-step traces (`Tool Execution Trace`), logging only safe metadata (never secrets or full private content).
- **Scope restrictions:** No arbitrary code execution, shell commands, model-supplied SQL, unrestricted filesystem writes, or external actions are permitted.

#### User Authentication & Data Isolation (Cycle 14)

Every private workspace view (`Home`, `AI Chat`, `My Documents`, `Notes`, `Ask My Documents`, `Voice Assistant`, and `AI Tools`) now requires an authenticated user session:

- **Password & Session Design:** Passwords use salted OpenSSL `hashlib.scrypt` (`N=16384`, `r=8`, `p=1`, `dklen=64`) verified via `hmac.compare_digest`. Active sessions use random opaque 256-bit tokens verified by `HMAC-SHA256` digest against SQLite `user_sessions` with expiry (`AUTH_SESSION_TTL_SECONDS`, default 12 hours) and server-side revocation on logout.
- **Data Isolation:** Each account gets its own `user_<id>` workspace (`workspaces.user_id`), and SQLite queries + file path resolution + ChromaDB retrieval (`user_id` metadata filters and SQLite ownership checks) enforce user ownership across Notes, My Documents, Semantic Search, RAG, and AI Agent.
- **Pre-Auth Data Migration Policy:** Existing SQLite rows (`workspaces`, `notes`, `documents`, `document_pages`) and pre-Cycle-14 ChromaDB vectors retain `user_id = NULL` during migration so historical data is preserved untouched and never silently assigned to an arbitrary newly registered user.
- **Environment & Limitations:** Set `AUTH_SECRET_KEY` in `.env` so session digests persist across server restarts (if omitted locally, a non-hardcoded CSPRNG per-process key is used). Because this is a local Python/Streamlit deployment without HTTPS termination, email verification, password reset flows, or external penetration testing, it is intended as a strong local/prototype security control rather than production multi-tenant hosting.

#### Gemini API Troubleshooting

- **`Gemini API key is not configured` warning:** Confirm `.env` exists in the project root (copied from `.env.example`), `GEMINI_API_KEY=` has a valid non-empty value, and restart `streamlit run app.py`.
- **`authentication failed` (HTTP 401/403):** Verify your key in Google AI Studio is active and has Gemini API permissions.
- **`quota or rate limit exceeded` (HTTP 429):** Free-tier rate limits apply; wait a short time before sending another prompt or check your quota in Google AI Studio.
- **`model not found` (HTTP 404):** Set `GEMINI_MODEL=` in `.env` to a `generateContent`-supported model available to your account.

### 7. Run Automated Tests & RAG Evaluation (Cycles 15–16)

With `(.venv)` active, install all project and test dependencies first:

```bash
python -m pip install -r requirements.txt
```

Then run compilation checks, unit/integration suites, and the Cycle 16 RAG evaluation:

```bash
# Syntax compilation check
python -m compileall -q app.py config components database services utils evaluation tests

# Run only the fast, isolated modular pytest unit suite (tests/unit/, no paid APIs)
python -m pytest tests/unit -m unit -v

# Run Cycle 16 offline end-to-end workflow integration & RAG evaluation suites (mocked Gemini)
python -m pytest -m workflow -v

# Run the complete pytest suite (unit + workflow integration + legacy unittest/AppTest; live tests skipped)
python -m pytest -v

# Inspect / run live external API integration tests (requires NEXORA_RUN_LIVE_TESTS=1 and real credentials; skipped otherwise)
python -m pytest -m integration -v

# Run the legacy unittest/AppTest suite directly
python -m unittest discover -s tests -v

# Run the Cycle 16 RAG evaluation harness (mocked offline vs opt-in live Gemini)
python -m evaluation.rag_evaluator --mode mocked
NEXORA_RUN_LIVE_TESTS=1 python -m evaluation.rag_evaluator --mode live
```

> **Test Suite Notes (`pytest` vs `unittest` vs Evaluation):**
> - **Modular unit tests (`pytest tests/unit -m unit -v`):** Use isolated `tmp_path` directories, temporary SQLite/ChromaDB databases, synthetic audio/PDFs, and mocked Gemini/Gnani/embedding doubles. They run offline without paid API calls and **do not prove live external API availability**.
> - **Cycle 16 workflow & RAG evaluation (`pytest -m workflow -v`):** Exercises multi-layer workflows (auth, workspace, SQLite, PDF extraction, chunking, `all-MiniLM-L6-v2` embeddings, ChromaDB, semantic search, RAG, productivity tools, AI agent, two-user isolation, and `AppTest` UI) using isolated `tmp_path` storage and mocked Gemini.
> - **Full `pytest` suite (`pytest -v`):** Runs modular unit tests (`tests/unit/`), Cycle 16 workflow/evaluation suites (`tests/integration/`), and existing `unittest`/`AppTest` suites (`tests/test_*.py`), while skipping live API tests (`tests/integration/test_live_services.py`) unless `NEXORA_RUN_LIVE_TESTS=1`.
> - **Legacy `unittest` runner (`python -m unittest discover -s tests -v`):** Runs only the legacy `tests/test_*.py` `unittest.TestCase` modules and does **not** run `pytest`-fixture modules under `tests/unit/` or `tests/integration/`.
> - **Opt-in live integration & live RAG evaluation:** Actually call live Gemini (`GEMINI_API_KEY`) and/or Gnani (`GNANI_API_KEY`) endpoints; skipped automatically during normal automated runs. See [docs/cycle-16-rag-evaluation-report.md](docs/cycle-16-rag-evaluation-report.md) for measured mocked vs. live RAG results.

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for our two-person Git workflow, branch naming conventions, and Pull Request rules.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
