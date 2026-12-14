# NEXORA AI

**Your Personal AI Knowledge Workspace**

NEXORA AI is a beginner-friendly Python and Streamlit project designed to become a personal knowledge workspace where you can organize notes and documents and query them using AI in future cycles.

> **Current status (Cycle 7):** Streamlit dashboard, 7-section sidebar navigation, persistent local SQLite storage (`data/nexora.db`), Notes CRUD, safe PDF/TXT document uploads (`data/documents/`), page-by-page PDF text extraction (`pypdf`), and the Gemini-powered **AI Chat** (`google-genai`) are active. OCR, RAG, embeddings, ChromaDB, and Gnani remain scheduled for future cycles.
> **Current status (Cycle 6):** Streamlit dashboard, 7-section sidebar navigation, persistent local SQLite storage (`data/nexora.db`), Notes CRUD, safe PDF/TXT document uploads (`data/documents/`), and the Gemini-powered **AI Chat** (`google-genai`) are active. RAG, embeddings, ChromaDB, and Gnani remain scheduled for future cycles.

## Purpose

The goal of NEXORA AI is to build a clean, modular personal knowledge assistant step by step:

1. Start with a solid Git workflow and reproducible Python environment (Cycle 1).
2. Establish a clean, modular Python and Streamlit architecture with separated UI, service, config, and storage layers (Cycle 2).
3. Build the Streamlit dashboard and workspace navigation (`Home`, `AI Chat`, `My Documents`, `Notes`, `Ask My Documents`, `Voice Assistant`, `AI Tools`) with clean placeholder views (Cycle 3).
4. Add persistent local SQLite database initialization and workspace metadata storage in `data/nexora.db` (Cycle 4).
5. Implement Notes CRUD and safe PDF/TXT document upload, validation, and local storage under `data/documents/` (Cycle 5).
6. Connect the Gemini-powered AI Chat assistant via the official `google-genai` SDK (Cycle 6).
7. Add page-by-page PDF text extraction (`pypdf`), whitespace normalization, status/error tracking, and per-page persistence in SQLite (Cycle 7).
8. Gradually add vector search (ChromaDB/RAG) and speech features in later cycles.
7. Gradually add text extraction, vector search (ChromaDB/RAG), and speech features in later cycles.

## Planned Features (Future Cycles)

These features are planned for upcoming development cycles and are **not** active yet:

- Personal document and note ingestion (OCR for scanned PDFs pending)
- Local vector storage and retrieval (ChromaDB / RAG)
- AI question-answering over personal knowledge
- Voice/speech support and workspace customization

## Tech Stack

**Active in Cycle 1–7:**
- **Language:** Python 3.11+ (Python 3.12 recommended)
- **UI Framework:** Streamlit (`streamlit>=1.40.0,<2.0.0`)
- **AI / LLM:** Google GenAI Python SDK (`google-genai>=1.0.0,<2.0.0`) using Gemini (`gemini-2.5-flash` default)
- **PDF Processing:** PyPDF (`pypdf>=5.0.0,<7.0.0`) for page-by-page text extraction (text PDFs only; OCR is not supported yet)
**Active in Cycle 1–6:**
- **Language:** Python 3.11+ (Python 3.12 recommended)
- **UI Framework:** Streamlit (`streamlit>=1.40.0,<2.0.0`)
- **AI / LLM:** Google GenAI Python SDK (`google-genai>=1.0.0,<2.0.0`) using Gemini (`gemini-2.5-flash` default)
- **Database:** Python built-in `sqlite3` (`database/sqlite_manager.py`, stored locally in `data/nexora.db`)
- **Configuration:** `python-dotenv` (`python-dotenv>=1.0.0,<2.0.0`) with `.env.example` and `config/settings.py`
- **Testing:** Python standard-library `unittest` + `streamlit.testing.v1.AppTest`

**Planned for Future Cycles:**
- **Vector Store & RAG:** ChromaDB + document retrieval
- **Voice / Speech:** Gnani

## Repository Structure

```text
NEXORA-AI/
├── .env.example              # Template for local environment variables (no secrets)
├── .gitignore                # Excludes .venv, .env, caches, local DBs, data/*, and macOS files
├── CONTRIBUTING.md           # Two-person Git branching and Pull Request workflow
├── LICENSE                   # MIT License
├── README.md                 # Project overview, architecture guide, and macOS setup
├── app.py                    # Main Streamlit entry point and page routing
├── requirements.txt          # Minimal bounded Python dependencies
├── assets/                   # Static UI assets (logo, icons, styles)
├── components/               # Reusable Streamlit UI, sidebar navigation, and page views
│   ├── __init__.py
│   ├── layout.py
│   ├── navigation.py
│   └── pages/                # Dedicated view module per workspace navigation section
│       ├── __init__.py
│       ├── ai_chat.py
│       ├── ai_tools.py
│       ├── ask_documents.py
│       ├── documents.py
│       ├── home.py
│       ├── notes.py
│       └── voice_assistant.py
├── config/                   # Centralized environment and path settings
│   ├── __init__.py
│   └── settings.py
├── data/                     # Local workspace data (contents excluded from Git)
├── database/                 # SQLite workspace persistence & ChromaDB placeholder
│   ├── __init__.py
│   ├── sqlite_manager.py
│   └── vector_store.py
├── services/                 # Pure-Python business logic & future AI/RAG/speech placeholders
│   ├── __init__.py
│   ├── ai_service.py
│   ├── document_service.py
│   ├── knowledge_service.py
│   ├── notes_service.py
│   ├── pdf_service.py
│   ├── speech_service.py
│   └── workspace_service.py
├── tests/                    # Automated unit, database, AI chat, PDF, and AppTest suite
├── tests/                    # Automated unit, database, AI chat, and AppTest suite
│   ├── __init__.py
│   ├── test_ai_chat.py
│   ├── test_architecture.py
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_notes_documents.py
│   └── test_pdf_processing.py
└── utils/                    # Reusable standard-library helper functions
    ├── __init__.py
    └── helpers.py
```

## Architecture Overview (Cycle 2–7)

NEXORA AI follows a layered, circular-import-free architecture so UI code remains separate from business logic and future storage/AI integrations:

- **`app.py`**: Thin Streamlit entry point that loads settings, initializes `WorkspaceService`, `AIService`, `NotesService`, `DocumentService`, and `PDFProcessingService`, renders the sidebar/header, handles startup/rendering errors safely, and dispatches to the active page view.
- **`config/`**: Loads `.env` safely via `python-dotenv` into an immutable `Settings` dataclass (`get_settings()`), applying safe defaults and masking API keys in summaries/logs.
- **`components/`**: Pure Streamlit presentation modules (`navigation.py`, `layout.py`, and `components/pages/*`) managing branded sidebar navigation, session-state routing, and dedicated views for `Home`, `AI Chat`, `My Documents`, `Notes`, `Ask My Documents`, `Voice Assistant`, and `AI Tools`.
- **`services/`**: UI-agnostic Python modules (`WorkspaceService`, `AIService`, `NotesService`, `DocumentService`, `PDFProcessingService`, plus placeholders `KnowledgeService` and `SpeechService` for future RAG and Gnani integrations). Service modules must not import `streamlit`. `PDFProcessingService` (`services/pdf_service.py`) reads only files managed by `DocumentService` without modifying originals, extracts text page by page via `pypdf`, normalizes whitespace while preserving paragraph breaks, skips unchanged files via SHA-256 hashing, enforces a 200-page / 10 MB limit, and stores status/errors (`processed`, `no_text` when OCR would be needed, `failed`).
- **`database/`**: `SQLiteManager` (`database/sqlite_manager.py`) manages local SQLite connections (`sqlite3`), schema initialization, workspace persistence, parameterized Notes & Document metadata CRUD, and `document_pages` per-page extracted-text storage; `VectorStoreManager` (`database/vector_store.py`) remains a ChromaDB placeholder.
## Architecture Overview (Cycle 2–6)

NEXORA AI follows a layered, circular-import-free architecture so UI code remains separate from business logic and future storage/AI integrations:

- **`app.py`**: Thin Streamlit entry point that loads settings, initializes `WorkspaceService`, `AIService`, `NotesService`, and `DocumentService`, renders the sidebar/header, handles startup/rendering errors safely, and dispatches to the active page view.
- **`config/`**: Loads `.env` safely via `python-dotenv` into an immutable `Settings` dataclass (`get_settings()`), applying safe defaults and masking API keys in summaries/logs.
- **`components/`**: Pure Streamlit presentation modules (`navigation.py`, `layout.py`, and `components/pages/*`) managing branded sidebar navigation, session-state routing, and dedicated views for `Home`, `AI Chat`, `My Documents`, `Notes`, `Ask My Documents`, `Voice Assistant`, and `AI Tools`.
- **`services/`**: UI-agnostic Python modules (`WorkspaceService`, `AIService`, `NotesService`, `DocumentService`, plus placeholders `KnowledgeService` and `SpeechService` for future RAG and Gnani integrations). Must not import `streamlit`.
- **`database/`**: `SQLiteManager` (`database/sqlite_manager.py`) manages local SQLite connections (`sqlite3`), schema initialization, workspace persistence, and parameterized Notes & Document metadata CRUD; `VectorStoreManager` remains a ChromaDB placeholder.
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

> **Security:** Never hardcode `GEMINI_API_KEY` in Python files or commit `.env` to Git.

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

#### Gemini API Troubleshooting

- **`Gemini API key is not configured` warning:** Confirm `.env` exists in the project root (copied from `.env.example`), `GEMINI_API_KEY=` has a valid non-empty value, and restart `streamlit run app.py`.
- **`authentication failed` (HTTP 401/403):** Verify your key in Google AI Studio is active and has Gemini API permissions.
- **`quota or rate limit exceeded` (HTTP 429):** Free-tier rate limits apply; wait a short time before sending another prompt or check your quota in Google AI Studio.
- **`model not found` (HTTP 404):** Set `GEMINI_MODEL=` in `.env` to a `generateContent`-supported model available to your account.

### 7. Run Automated Tests

With `(.venv)` active, run syntax compilation checks and the unit/Streamlit `AppTest` suite:

```bash
python -m compileall -q app.py config components database services utils tests
python -m unittest discover -s tests -v
```

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for our two-person Git workflow, branch naming conventions, and Pull Request rules.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
