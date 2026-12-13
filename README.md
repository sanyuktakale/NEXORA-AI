# NEXORA AI

**Your Personal AI Knowledge Workspace**

NEXORA AI is a beginner-friendly Python and Streamlit project designed to become a personal knowledge workspace where you can organize notes and documents and query them using AI in future cycles.

> **Current status (Cycle 1):** Project foundation, Git workflow, and local Python development environment setup. AI features are not implemented yet.

## Purpose

The goal of NEXORA AI is to build a clean, modular personal knowledge assistant step by step:

1. Start with a solid Git workflow and reproducible Python environment (Cycle 1).
2. Gradually add document management, search, and AI-powered knowledge features in later cycles.

## Planned Features (Future Cycles)

These features are planned for upcoming development cycles and are **not** included in Cycle 1:

- Personal document and note ingestion
- Local vector storage and retrieval (RAG)
- AI question-answering over personal knowledge
- Voice/speech support and workspace customization

## Tech Stack

**Active in Cycle 1:**
- **Language:** Python 3.11+ (Python 3.12 recommended)
- **UI Framework:** Streamlit (`streamlit>=1.40.0,<2.0.0`)
- **Configuration:** `python-dotenv` (`python-dotenv>=1.0.0,<2.0.0`) with `.env.example`

**Planned for Future Cycles:**
- **LLM / AI:** Gemini
- **Vector Store:** ChromaDB
- **Voice / Speech:** Gnani

## Repository Structure

```text
NEXORA-AI/
├── .env.example        # Template for local environment variables (no secrets)
├── .gitignore          # Excludes .venv, .env, caches, local DBs, and macOS files
├── CONTRIBUTING.md     # Two-person Git branching and Pull Request workflow
├── LICENSE             # MIT License
├── README.md           # Project overview and macOS setup guide
├── app.py              # Minimal initial Streamlit application
└── requirements.txt    # Minimum Python dependencies for Cycle 1
```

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

`.env` is listed in `.gitignore`, so it stays private on your machine and will not be committed to Git. No API keys are needed to run Cycle 1.

### 6. Start the Streamlit Application

With `(.venv)` still active, start the app:

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) and open it in your browser. Press `Ctrl + C` in Terminal to stop the server.

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for our two-person Git workflow, branch naming conventions, and Pull Request rules.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
