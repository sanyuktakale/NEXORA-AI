# Contributing to NEXORA AI

Welcome! This guide explains the Git workflow for our two-person team (**Rajvardhan Kale** and **Sanyukta Kale**) on macOS.

## Team Workflow Overview

We use a **Developer + Reviewer** workflow:

- Every change is built on a dedicated **feature branch** (`feature/<first-name>-cycle-<nn>-<short-topic>`).
- **Only the other developer** reviews the assigned feature Pull Request (PR): if Rajvardhan opens a PR, Sanyukta reviews it; if Sanyukta opens a PR, Rajvardhan reviews it.
- **Never** commit or push directly to `develop` or `main`.

## Branch Conventions

| Branch | Purpose | Direct Commits / Pushes? |
| --- | --- | --- |
| `develop` | Current integration branch and GitHub default branch | Never |
| `main` | Reserved for stable releases (established when the first stable release is prepared) | Never |
| `feature/<first-name>-cycle-<nn>-<short-topic>` | Active work for a specific cycle/task | Yes (your own feature branch) |

> **Note:** Do not try to check out `main` during Cycle development—`develop` is the current integration and default branch until the first stable release prepares `main`.

### Feature Branch Naming

Use lowercase letters, numbers, and hyphens:

```text
feature/<first-name>-cycle-<nn>-<short-topic>
```

Examples:
- `feature/raj-cycle-01-environment`
- `feature/sanyukta-cycle-02-ui-layout`

## Roles and Responsibilities

### Developer Responsibilities
- Sync `develop` before starting new work and branch off `develop` using `feature/<first-name>-cycle-<nn>-<short-topic>`.
- Keep changes focused on the assigned cycle/task without breaking existing working code.
- Test setup, syntax, `.gitignore` rules, and the Streamlit app in a clean virtual environment before pushing.
- Never commit `.env`, `.venv/`, caches, local databases, or macOS `.DS_Store` files.
- Open a PR targeting `develop` with an accurate description of the files changed and checks actually executed.
- Address all reviewer feedback on the same feature branch without force-pushing or opening duplicate PRs.

### Reviewer Responsibilities
- Only the teammate who did **not** author the PR acts as the reviewer for that feature PR.
- Inspect all changed files against the cycle requirements, Python/dependency compatibility, and `.gitignore` coverage.
- Verify the PR description accurately matches the actual diff (no missing or fabricated files).
- Test the branch locally if needed, leave clear feedback, and approve only when issues are resolved.

## Step-by-Step Git Workflow (macOS Terminal)

These commands work for either developer. Replace `<first-name>`, `<nn>`, and `<short-topic>` with your own branch details (for example, `feature/raj-cycle-01-environment`).

### 1. Sync `develop` and Create Your Feature Branch

```bash
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feature/<first-name>-cycle-<nn>-<short-topic>
```

Check which branch you are on at any time:

```bash
git branch
```

### 2. Make Focused Changes and Check Status

After editing files, inspect what changed:

```bash
git status
git diff --check
git diff
```

Verify that `.env`, `.venv/`, caches, local database files, and macOS `.DS_Store` files do **not** appear in `git status`.

### 3. Stage and Commit Your Changes

Stage only the intended project files and commit with a clear message:

```bash
git add <file1> <file2>
git commit -m "Cycle <nn>: <short summary of change>"
```

### 4. Push Your Feature Branch to GitHub

```bash
git push -u origin feature/<first-name>-cycle-<nn>-<short-topic>
```

> **Important:** Only push your `feature/<first-name>-cycle-<nn>-<short-topic>` branch. Never commit or push directly to `develop` or `main`.

### 5. Pull Request Process

1. Open the GitHub repository in your browser.
2. Create a Pull Request:
   - **Base branch:** `develop`
   - **Compare branch:** `feature/<first-name>-cycle-<nn>-<short-topic>`
3. Write an accurate PR description listing only the files actually changed, dependencies added, and tests actually executed.
4. Assign the **other developer** as Reviewer.
5. If changes are requested, commit and push fixes to the same `feature/...` branch so the existing PR updates automatically.

### 6. Approval, Merge, and Synchronization

1. Once the assigned reviewer approves the PR and checks pass, merge the PR into `develop` via GitHub (do not self-merge without review).
2. After the merge, both developers synchronize their local `develop` branch and clean up the merged local feature branch:

```bash
git switch develop
git pull --ff-only origin develop
git branch -d feature/<first-name>-cycle-<nn>-<short-topic>
```

## Pull Request Checklist

Before requesting a review, verify:

- [ ] You are on a `feature/<first-name>-cycle-<nn>-<short-topic>` branch (not `develop` or `main`).
- [ ] Only files needed for the current cycle are changed.
- [ ] `.env`, `.venv/`, `.DS_Store`, caches, and local data/databases are not tracked by Git.
- [ ] `.env.example` contains placeholder variable names only (no real or dummy API keys).
- [ ] `requirements.txt` contains bounded, compatible dependencies.
- [ ] Setup, `AppTest`, and `streamlit run app.py` checks pass on Python 3.11+ (Python 3.12 recommended).
- [ ] The PR description matches the actual `git diff` and lists only tests actually run.
