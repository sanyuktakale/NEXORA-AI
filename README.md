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
- **Language:** Python 3.10+
- **UI Framework:** Streamlit (`streamlit`)
- **Configuration:** `python-dotenv` with `.env.example`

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

### 1. Prerequisites

Make sure you have:
- **macOS Terminal** (open via Spotlight with `Cmd + Space`, type `Terminal`, press Enter)
- **Git** (`git --version`)
- **Python 3.10 or newer** (`python3 --version`)

### 2. Clone the Repository and Check Out Your Branch

```bash
git clone https://github.com/sanyuktakale/NEXORA-AI.git
cd NEXORA-AI
```

Switch to `develop` (or your assigned feature branch — see [CONTRIBUTING.md](CONTRIBUTING.md) before making any changes):

```bash
git checkout develop
```

### 3. Create and Activate a Python Virtual Environment

A virtual environment (`.venv`) keeps this project's packages isolated from the rest of your Mac.

Create `.venv` in the project root:

```bash
python3 -m venv .venv
```

Activate `.venv` in macOS (`zsh` / `bash`):

```bash
source .venv/bin/activate
```

When active, your Terminal prompt will start with `(.venv)`.

> **Tip:** To deactivate the environment later, run `deactivate`.

### 4. Upgrade `pip` and Install Dependencies

With `(.venv)` active, run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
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
