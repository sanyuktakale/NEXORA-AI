# Contributing to NEXORA AI

Welcome! This guide explains the Git workflow for our two-person team (**Rajvardhan Kale** and **Sanyukta Kale**) on macOS.

## Team Workflow Overview

We use a **Developer + Reviewer** workflow with protected shared branches:

- Every change is built on a dedicated **feature branch**.
- The teammate who did not write the code acts as the **Reviewer** on a Pull Request (PR).
- **Never** commit or push directly to `main` or `develop`.

For Cycle 1:
- **Developer:** Rajvardhan Kale
- **Reviewer:** Sanyukta Kale

## Branch Conventions

We use three types of branches:

| Branch | Purpose | Direct Commits / Pushes? |
| --- | --- | --- |
| `main` | Stable, tested releases only | Never |
| `develop` | Shared integration branch for completed cycles | Never |
| `feature/<name>-cycle-<nn>-<topic>` | Active work for a specific cycle/task | Yes (your own feature branch) |

### Feature Branch Naming

Use lowercase letters, numbers, and hyphens:

```text
feature/<first-name>-cycle-<two-digit-number>-<short-topic>
```

Examples:
- `feature/raj-cycle-01-environment`
- `feature/sanyukta-cycle-02-ui-layout`

## Step-by-Step Git Workflow (macOS Terminal)

### 1. Start from an Up-to-Date `develop` Branch

Before creating a new feature branch, pull the latest `develop`:

```bash
git checkout develop
git pull origin develop
```

### 2. Create Your Feature Branch

```bash
git checkout -b feature/raj-cycle-01-environment
```

Check which branch you are on at any time:

```bash
git branch
```

### 3. Make Small, Focused Changes and Check Status

After editing files, inspect what changed:

```bash
git status
git diff
```

Verify that `.env`, `.venv/`, caches, and macOS `.DS_Store` files do **not** show up in `git status`.

### 4. Stage and Commit Your Changes

```bash
git add <file1> <file2>
git commit -m "Cycle 1: set up Python environment and project docs"
```

Keep commit messages short, clear, and written in the imperative mood (e.g., `"Add .gitignore for Python and macOS"`).

### 5. Push Your Feature Branch to GitHub

```bash
git push -u origin feature/raj-cycle-01-environment
```

> **Important:** Only push your `feature/...` branch. Never run `git push origin main` or `git push origin develop`.

### 6. Open a Pull Request (PR)

1. Go to the GitHub repository in your browser.
2. Open a Pull Request:
   - **Base branch:** `develop`
   - **Compare branch:** your `feature/...` branch
3. Request a review from your teammate (**Sanyukta Kale** or **Rajvardhan Kale**).
4. Wait for approval before merging. Do not self-merge without review.

### 7. After the PR Is Merged

Once your PR is merged into `develop`, switch back and update your local `develop`:

```bash
git checkout develop
git pull origin develop
git branch -d feature/raj-cycle-01-environment
```

## Pull Request Checklist

Before requesting a review, verify:

- [ ] You are on a `feature/...` branch (not `main` or `develop`).
- [ ] Only files needed for the current cycle are changed.
- [ ] `.env`, `.venv/`, `.DS_Store`, caches, and local data are not tracked by Git.
- [ ] `.env.example` contains placeholder variable names only (no real or dummy API keys).
- [ ] `requirements.txt` contains only necessary dependencies.
- [ ] Setup and run steps in `README.md` work on a clean virtual environment.
