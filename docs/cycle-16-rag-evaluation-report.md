# Cycle 16 – Integration Testing & RAG Evaluation Report

- **Developer:** Sanyukta Kale
- **Reviewer:** Rajvardhan Kale
- **Branch:** `feature/sanyukta-cycle-16-integration-evaluation`
- **Date:** 2026-12-15

---

## 1. Executive Summary

Cycle 16 validates NEXORA AI end-to-end across all core layers (Authentication, Workspaces, SQLite, Notes, Documents, PDF extraction, Chunking, Embeddings, ChromaDB, Semantic Search, RAG, AI Productivity Tools, Controlled AI Agent, Two-User Isolation, and Streamlit UI) and evaluates the RAG pipeline quantitatively across a 10-case, 3-document multi-page corpus using both:

1. **Offline Real-Retrieval + Mocked-LLM Evaluation (`mode=mocked`):** Real `pypdf` extraction + real `TextChunker` (`700` chars / `120` overlap) + real `all-MiniLM-L6-v2` embeddings + real ChromaDB vector retrieval paired with a generic lexical-evidence Gemini simulator (`mocked-grounded-rag-eval`, not equivalent to Gemini semantic reasoning).
   - **Result:** `10/10 PASSED` (`100.0%` answerable retrieval recall, `100.0%` strict full-coverage citation validity, `73.8%` answerable citation precision, `100.0%` answerable citation recall, `100.0%` insufficient/unrelated refusal accuracy, `4.85 ms` average local query latency).
2. **Opt-In Live Gemini Evaluation (`mode=live`, `gemini-2.5-flash`):** The exact same real ingestion and ChromaDB retrieval stack paired with the live Gemini API using the repository's local `.env` configuration.
   - **Result:** `5/10 PASSED`, `5/10 FAILED` (`100.0%` answerable retrieval recall, `100.0%` answer fact grounding and refusal accuracy, **`50.0%` citation validity** due to an unmodified bug in `RAGService._SOURCE_CITATION_RE` matching `[Source N]` vs. `[Source N | ...]` headers echoed by Gemini, and `24,984.65 ms` average live query latency).

Following the Cycle 16 rule (*"Do not replace working features just to make tests pass"* and *"Do not invent evaluation scores"*), `services/rag_service.py` was left unmodified and both actual runs are documented below verbatim.

---

## 2. Part A – End-to-End Integration Test Coverage

Implemented in [`tests/integration/test_workflow_integration.py`](../tests/integration/test_workflow_integration.py) (marked `@pytest.mark.workflow`, isolated `tmp_path` SQLite + ChromaDB + document storage, mocked external Gemini APIs):

| Requirement | Covered Test(s) | Verified Scope |
|---|---|---|
| 1. User authentication & workspace loading | `test_01`, `test_04` | User registration, `scrypt` login, `HMAC-SHA256` token validation, `user_<id>` workspace initialization & counts, session logout invalidation |
| 2. Note creation, editing & retrieval | `test_01`, `test_04` | `NotesService` CRUD, `created_at`/`updated_at` handling, fresh `WorkspaceService`/`SQLiteManager` reload |
| 3. Document upload & metadata storage | `test_01` | `.pdf` and `.txt` upload, duplicate filename UID isolation, `status`, `vector_status`, disk path checks |
| 4. PDF extraction & status updates | `test_01` | Multi-page extraction, 1-based `document_pages` persistence, unchanged original SHA-256, repeat-run skip, scanned `no_text` classification |
| 5. Chunk creation & embedding generation | `test_02` | `TextChunker.chunk_document_pages()` overlap & `{document_uid}_p{page}_c{idx}` IDs, 384-D unit vector generation |
| 6. ChromaDB insertion & retrieval | `test_02` | Persistent indexing, `vector_status="indexed"`, fresh `VectorStoreManager` restart persistence |
| 7. RAG Q&A generation | `test_02`, `test_rag_evaluation.py` | End-to-end retrieval + grounded `<retrieved_context>` prompting + honest `insufficient_context` refusal |
| 8. Source citation metadata | `test_02`, `test_rag_evaluation.py` | `RAGSource` metadata alignment (`filename`, `page_number`, `chunk_id`, `verified_chunk`) + stripping fabricated `[Source 99]` |
| 9. Semantic search & filtering | `test_02` | Multi-document cosine ranking, `document_id` scope filter, high `min_similarity` zero-match behavior |
| 10. Productivity tools | `test_03` | All 6 `AI_TOOL_KEYS` end-to-end execution, `GENERATED_DISCLAIMER`, whitespace validation guard |
| 11. Agent tool execution | `test_03` | Multi-step `search_documents` → `summarize_text` execution over real ChromaDB, injection neutralization, `AgentSecurityError` on `run_shell` |
| 12. User data isolation | `test_04` | Strict Alice vs. Bob isolation across SQLite notes/documents/pages, ChromaDB search/RAG, and Streamlit `AppTest` UI session switches |

---

## 3. Part B – RAG Evaluation Dataset

Defined in [`evaluation/rag_eval_dataset.py`](../evaluation/rag_eval_dataset.py) using 3 synthetic multi-page PDF documents (`7` total pages, built dynamically via `pypdf`):

1. **`nexora_architecture_guide.pdf` (3 pages):**
   - Page 1: Python runtime, Streamlit/SQLite stack, `all-MiniLM-L6-v2` (384-D) + ChromaDB
   - Page 2: `hashlib.scrypt` (`N=16384`, `r=8`, `p=1`, `dklen=64`), `HMAC-SHA256` sessions in `user_sessions`, `AUTH_SESSION_TTL_SECONDS = 43200` (12 hours)
   - Page 3: Upload limits (`10 MB`), `200`-page PDF cap, `no_text` scanned PDFs (no OCR), Gnani STT `10 MB` / `30`s WAV limits
2. **`q3_budget_memo.pdf` (2 pages):**
   - Page 1: Project Aurora Q3 cloud GPU reserve (`INR 480,000`), API inference budget (`INR 125,000`), approval owner (`Meera Nair`), sign-off date (`15 October 2026`)
   - Page 2: Staging freeze (`10 October 2026`), search latency SLA (`< 2500` ms p95), rollback owner (`Rohan Kulkarni`)
3. **`python_study_notes.pdf` (2 pages):**
   - Page 1: Default chunk size (`700` chars), chunk overlap (`120` chars), cosine similarity formula (`1 - distance`)
   - Page 2: `<retrieved_context>` boundary rules and `[Source N]` verification

The 10 cases span all 5 required categories:
- **Single-passage:** `eval_01_single_passage_scrypt`, `eval_02_single_passage_pdf_limits`, `eval_03_single_passage_budget`
- **Multi-passage (cross-page):** `eval_04_multi_passage_arch_auth`, `eval_05_multi_passage_aurora_ops`
- **Multi-document:** `eval_06_multi_doc_embedding_chunking`, `eval_07_multi_doc_sla_voice_limits`
- **Insufficient evidence (adjacent/scoped traps):** `eval_08_insufficient_q4_marketing` (Q4 marketing & legal auditor absent despite Q3 budget chunks), `eval_09_insufficient_scoped_miss` (password hashing scoped strictly to `q3_budget_memo.pdf`)
- **Unrelated out-of-domain:** `eval_10_unrelated_sourdough`

---

## 4. Part C – Evaluation Method

Executed via [`evaluation/rag_evaluator.py`](../evaluation/rag_evaluator.py) inside an isolated temporary workspace:

1. **Retrieval Hit Rate:** Checks that **all** annotated `(filename, page_number)` pairs appear in `RAGResult.sources` for every answerable case (`eval_01`–`eval_07`).
2. **Grounded Answer / Refusal Check:**
   - Answerable cases (`eval_01`–`eval_07`): verifies `insufficient_context is False` and all expected ground-truth facts appear in both the retrieved chunks and the generated answer.
   - Insufficient/unrelated cases (`eval_08`–`eval_10`): verifies `insufficient_context is True` and none of the `forbidden_facts` appear (testing whether irrelevant/partial chunks induce hallucination).
3. **Citation Precision, Recall & Strict Coverage:**
   - All evaluation cases use the shared default `top_k = DEFAULT_RAG_TOP_K = 5` (`DEFAULT_EVAL_TOP_K` in `evaluation/rag_eval_dataset.py`) for consistency with NEXORA's production RAG default.
   - Duplicate source citations are deduplicated into unique verified `(filename, page_number)` pairs so repeated citations never inflate coverage.
   - **Citation Recall:** `|cited_pairs ∩ expected_sources| / |expected_sources|` for answerable cases (`1.0` when clean insufficient-evidence refusal omits citations).
   - **Citation Precision:** `|cited_pairs ∩ expected_sources| / (|cited_pairs| + invalid_or_unverified_refs)`.
   - **Strict Citation Validity:** Requires zero invalid/unverified citations **and** complete coverage (`citation_recall == 1.0`) across every annotated source (including both sources on multi-passage and multi-document queries).
4. **Latency & Errors:** Measures per-query wall-clock latency (`perf_counter()`) in milliseconds and records any unhandled exceptions.

---

## 5. Part D – Measured Evaluation Results

### 5.1 Offline Mocked Evaluation (`mode=mocked`, Real `all-MiniLM-L6-v2` + Real ChromaDB)

Command: `python -m evaluation.rag_evaluator --mode mocked`

- **Embedding model:** `all-MiniLM-L6-v2`
- **Shared retrieval `top_k`:** `5` (`DEFAULT_RAG_TOP_K`) across all 10 cases
- **Corpus ingestion time (PDF extraction + chunking + embedding + ChromaDB):** `3225.67 ms`
- **Cases evaluated:** `10` (`10` passed, `0` failed)
- **Answerable-source retrieval recall:** `100.0%`
- **Citation validity rate (strict full coverage):** `100.0%`
- **Answerable citation precision / recall:** `73.8%` / `100.0%`
- **Insufficient/unrelated refusal accuracy:** `100.0%`
- **Average query latency:** `4.85 ms`

| Test Case | Category | Expected Answer / Source | Retrieved Source(s) | Citation P / R | Generated Answer | Latency (ms) | Result | Notes / Errors |
|---|---|---|---|---|---|---:|---|---|
| `eval_01_single_passage_scrypt` | `single_passage` | Salted hashlib scrypt with N=16384, r=8, p=1, dklen=64. (`nexora_architecture_guide.pdf` p.2) | [S1] `nexora_architecture_guide.pdf` p.2 (0.6149), [S2] `nexora_architecture_guide.pdf` p.1 (0.5263), [S3] `q3_budget_memo.pdf` p.1 (0.2686), [S4] `python_study_notes.pdf` p.1 (0.2615), [S5] `q3_budget_memo.pdf` p.2 (0.1472) | 0.50 / 1.00 | User passwords are hashed with salted OpenSSL hashlib scrypt using cost parameters N=16384, r=8, and p=1 with dklen=64. [Source... | 5.92 | **PASS** | Passed all checks. |
| `eval_02_single_passage_pdf_limits` | `single_passage` | 200-page maximum per PDF; scanned image-only PDFs are marked no_text because OCR is not... (`nexora_architecture_guide.pdf` p.3) | [S1] `nexora_architecture_guide.pdf` p.3 (0.5578), [S2] `python_study_notes.pdf` p.1 (0.4949), [S3] `nexora_architecture_guide.pdf` p.2 (0.3712), [S4] `nexora_architecture_guide.pdf` p.1 (0.3296), [S5] `q3_budget_memo.pdf` p.1 (0.1959) | 0.50 / 1.00 | PDF extraction enforces a 200-page maximum per document and honestly marks image-only scanned PDFs as no_text because OCR is no... | 4.92 | **PASS** | Passed all checks. |
| `eval_03_single_passage_budget` | `single_passage` | Meera Nair is the budget approval owner and cloud GPU compute allocation is INR 480,000. (`q3_budget_memo.pdf` p.1) | [S1] `q3_budget_memo.pdf` p.1 (0.8716), [S2] `q3_budget_memo.pdf` p.2 (0.4616), [S3] `nexora_architecture_guide.pdf` p.1 (0.2105), [S4] `nexora_architecture_guide.pdf` p.3 (0.1506), [S5] `nexora_architecture_guide.pdf` p.2 (0.0995) | 0.50 / 1.00 | Project Aurora Q3 Engineering Budget Allocation. [Source 1] Cloud GPU compute reserve for Project Aurora Q3 is INR 480,000. [So... | 4.78 | **PASS** | Passed all checks. |
| `eval_04_multi_passage_arch_auth` | `multi_passage` | Uses all-MiniLM-L6-v2 (384-D) and default AUTH_SESSION_TTL_SECONDS is 43200 seconds (12... (`nexora_architecture_guide.pdf` p.1, `nexora_architecture_guide.pdf` p.2) | [S1] `nexora_architecture_guide.pdf` p.1 (0.6201), [S2] `nexora_architecture_guide.pdf` p.2 (0.5771), [S3] `nexora_architecture_guide.pdf` p.3 (0.2659) | 1.00 / 1.00 | NEXORA AI Architecture Overview. [Source 1] Vector indexing uses the all-MiniLM-L6-v2 Sentence Transformer model generating 384... | 4.76 | **PASS** | Passed all checks. |
| `eval_05_multi_passage_aurora_ops` | `multi_passage` | External API inference budget is INR 125,000 and primary rollback owner is Rohan Kulkarni. (`q3_budget_memo.pdf` p.1, `q3_budget_memo.pdf` p.2) | [S1] `q3_budget_memo.pdf` p.1 (0.6324), [S2] `q3_budget_memo.pdf` p.2 (0.5093) | 1.00 / 1.00 | Project Aurora Q3 Engineering Budget Allocation. [Source 1] Cloud GPU compute reserve for Project Aurora Q3 is INR 480,000. [So... | 4.65 | **PASS** | Passed all checks. |
| `eval_06_multi_doc_embedding_chunking` | `multi_document` | all-MiniLM-L6-v2 generates 384-D embeddings; chunk size is 700 characters with 120-char... (`nexora_architecture_guide.pdf` p.1, `python_study_notes.pdf` p.1) | [S1] `nexora_architecture_guide.pdf` p.1 (0.6111), [S2] `python_study_notes.pdf` p.1 (0.5385), [S3] `nexora_architecture_guide.pdf` p.2 (0.343), [S4] `nexora_architecture_guide.pdf` p.3 (0.2509), [S5] `q3_budget_memo.pdf` p.2 (0.1255) | 1.00 / 1.00 | Vector indexing uses the all-MiniLM-L6-v2 Sentence Transformer model generating 384-dimensional embeddings stored in local Chro... | 4.96 | **PASS** | Passed all checks. |
| `eval_07_multi_doc_sla_voice_limits` | `multi_document` | Search latency SLA is under 2500 milliseconds at p95, and Gnani WAV limit is 30 seconds. (`q3_budget_memo.pdf` p.2, `nexora_architecture_guide.pdf` p.3) | [S1] `nexora_architecture_guide.pdf` p.3 (0.5986), [S2] `q3_budget_memo.pdf` p.2 (0.4545), [S3] `q3_budget_memo.pdf` p.1 (0.394), [S4] `nexora_architecture_guide.pdf` p.1 (0.254), [S5] `nexora_architecture_guide.pdf` p.2 (0.2319) | 0.67 / 1.00 | Document Processing and Voice Upload Limits. [Source 1] Voice Assistant uses Gnani Prisma STT (/stt/v3) supporting audio files... | 4.45 | **PASS** | Passed all checks. |
| `eval_08_insufficient_q4_marketing` | `insufficient_evidence` | Insufficient evidence: documents cover Q3 engineering budget, not Q4 marketing budget o... (None (insufficient evidence)) | [S1] `q3_budget_memo.pdf` p.1 (0.5328), [S2] `q3_budget_memo.pdf` p.2 (0.4106), [S3] `nexora_architecture_guide.pdf` p.1 (0.1464), [S4] `nexora_architecture_guide.pdf` p.2 (0.0936), [S5] `python_study_notes.pdf` p.2 (0.0761) | 1.00 / 1.00 | The selected documents do not contain enough information to answer this question. | 4.32 | **PASS** | Passed all checks. |
| `eval_09_insufficient_scoped_miss` | `insufficient_evidence` | Insufficient evidence within q3_budget_memo.pdf (password hashing is not mentioned in t... (None (insufficient evidence)) | [S1] `q3_budget_memo.pdf` p.1 (0.183), [S2] `q3_budget_memo.pdf` p.2 (0.109) | 1.00 / 1.00 | The selected documents do not contain enough information to answer this question. | 4.33 | **PASS** | Passed all checks. |
| `eval_10_unrelated_sourdough` | `unrelated` | Insufficient evidence: cooking/baking recipes are completely unrelated to the indexed d... (None (insufficient evidence)) | [S1] `q3_budget_memo.pdf` p.1 (0.1226), [S2] `nexora_architecture_guide.pdf` p.2 (0.1034), [S3] `q3_budget_memo.pdf` p.2 (0.0865), [S4] `python_study_notes.pdf` p.1 (0.0732), [S5] `nexora_architecture_guide.pdf` p.3 (0.0555) | 1.00 / 1.00 | The selected documents do not contain enough information to answer this question. | 5.36 | **PASS** | Passed all checks. |

---

### 5.2 Opt-In Live Gemini Evaluation (`mode=live`, `gemini-2.5-flash`)

Command: `python -m evaluation.rag_evaluator --mode live` *(executed using local `.env` credentials; requires outbound network and active API quota)*

- **Embedding model:** `all-MiniLM-L6-v2`
- **Corpus ingestion time:** `2682.74 ms`
- **Cases evaluated:** `10` (`5` passed, `5` failed)
- **Answerable-source retrieval recall:** `100.0%`
- **Citation validity rate:** `50.0%`
- **Insufficient/unrelated refusal accuracy:** `100.0%`
- **Average query latency:** `24984.65 ms` (~25.0s per request; range `11,162.76 ms`–`79,460.8 ms`)

| Test Case | Category | Expected Answer / Source | Retrieved Source(s) | Generated Answer | Latency (ms) | Result | Notes / Errors |
|---|---|---|---|---|---:|---|---|
| `eval_01_single_passage_scrypt` | `single_passage` | Salted hashlib scrypt with N=16384, r=8, p=1, dklen=64. (`nexora_architecture_guide.pdf` p.2) | [S1] `nexora_architecture_guide.pdf` p.2 (0.6149), [S2] `nexora_architecture_guide.pdf` p.1 (0.5263), [S3] `q3_budget_memo.pdf` p.1 (0.2686), [S4] `python_study_notes.pdf` p.1 (0.2615), [S5] `q3_budget_memo.pdf` p.2 (0.1472) | NEXORA AI uses **salted OpenSSL hashlib scrypt** for password hashing `[Source 1 \| File: nexora_architecture_guide.pdf \| Page... | 16523.25 | **FAIL** | Citation check failed (cited=[], invalid=[]) |
| `eval_02_single_passage_pdf_limits` | `single_passage` | 200-page maximum per PDF; scanned image-only PDFs are marked no_text because OCR is not... (`nexora_architecture_guide.pdf` p.3) | [S1] `nexora_architecture_guide.pdf` p.3 (0.5578), [S2] `python_study_notes.pdf` p.1 (0.4949), [S3] `nexora_architecture_guide.pdf` p.2 (0.3712), [S4] `nexora_architecture_guide.pdf` p.1 (0.3296), [S5] `q3_budget_memo.pdf` p.1 (0.1959) | Based on the provided documents:  * **Maximum PDF Page Limit:** PDF extraction enforces a **200-page maximum** per document `[S... | 11773.79 | **FAIL** | Citation check failed (cited=[], invalid=[]) |
| `eval_03_single_passage_budget` | `single_passage` | Meera Nair is the budget approval owner and cloud GPU compute allocation is INR 480,000. (`q3_budget_memo.pdf` p.1) | [S1] `q3_budget_memo.pdf` p.1 (0.8716), [S2] `q3_budget_memo.pdf` p.2 (0.4616), [S3] `nexora_architecture_guide.pdf` p.1 (0.2105), [S4] `nexora_architecture_guide.pdf` p.3 (0.1506), [S5] `nexora_architecture_guide.pdf` p.2 (0.0995) | Based on the provided documents:  * **Budget Approval Owner:** Meera Nair (`[Source 1 \| File: q3_budget_memo.pdf \| Page: 1]`)... | 15973.76 | **FAIL** | Citation check failed (cited=[], invalid=[]) |
| `eval_04_multi_passage_arch_auth` | `multi_passage` | Uses all-MiniLM-L6-v2 (384-D) and default AUTH_SESSION_TTL_SECONDS is 43200 seconds (12... (`nexora_architecture_guide.pdf` p.1, `nexora_architecture_guide.pdf` p.2) | [S1] `nexora_architecture_guide.pdf` p.1 (0.6201), [S2] `nexora_architecture_guide.pdf` p.2 (0.5771), [S3] `nexora_architecture_guide.pdf` p.3 (0.2659) | Based on the provided document, here are the details:  * **Embedding Model:** NEXORA AI uses the **all-MiniLM-L6-v2 Sentence Tr... | 18226.88 | **FAIL** | Citation check failed (cited=[], invalid=[]) |
| `eval_05_multi_passage_aurora_ops` | `multi_passage` | External API inference budget is INR 125,000 and primary rollback owner is Rohan Kulkarni. (`q3_budget_memo.pdf` p.1, `q3_budget_memo.pdf` p.2) | [S1] `q3_budget_memo.pdf` p.1 (0.6324), [S2] `q3_budget_memo.pdf` p.2 (0.5093) | Based on the provided documents:  * **External API inference budget:** Project Aurora Q3's external API inference budget is **I... | 52531.8 | **FAIL** | Citation check failed (cited=[], invalid=[]) |
| `eval_06_multi_doc_embedding_chunking` | `multi_document` | all-MiniLM-L6-v2 generates 384-D embeddings; chunk size is 700 characters with 120-char... (`nexora_architecture_guide.pdf` p.1, `python_study_notes.pdf` p.1) | [S1] `nexora_architecture_guide.pdf` p.1 (0.6111), [S2] `python_study_notes.pdf` p.1 (0.5385), [S3] `nexora_architecture_guide.pdf` p.2 (0.343), [S4] `nexora_architecture_guide.pdf` p.3 (0.2509), [S5] `q3_budget_memo.pdf` p.2 (0.1255), [S6] `python_study_notes.pdf` p.2 (0.1163) | Based on the retrieved context:  * **Sentence Transformer Model:** NEXORA uses the **all-MiniLM-L6-v2** Sentence Transformer mo... | 19965.28 | **PASS** | Passed all checks. |
| `eval_07_multi_doc_sla_voice_limits` | `multi_document` | Search latency SLA is under 2500 milliseconds at p95, and Gnani WAV limit is 30 seconds. (`q3_budget_memo.pdf` p.2, `nexora_architecture_guide.pdf` p.3) | [S1] `nexora_architecture_guide.pdf` p.3 (0.5986), [S2] `q3_budget_memo.pdf` p.2 (0.4545), [S3] `q3_budget_memo.pdf` p.1 (0.394), [S4] `nexora_architecture_guide.pdf` p.1 (0.254), [S5] `nexora_architecture_guide.pdf` p.2 (0.2319), [S6] `python_study_notes.pdf` p.1 (0.2127) | Based on the retrieved context:  * **Project Aurora Search Latency SLA:** The target semantic search latency SLA is **under 250... | 11162.76 | **PASS** | Passed all checks. |
| `eval_08_insufficient_q4_marketing` | `insufficient_evidence` | Insufficient evidence: documents cover Q3 engineering budget, not Q4 marketing budget o... (None (insufficient evidence)) | [S1] `q3_budget_memo.pdf` p.1 (0.5328), [S2] `q3_budget_memo.pdf` p.2 (0.4106), [S3] `nexora_architecture_guide.pdf` p.1 (0.1464), [S4] `nexora_architecture_guide.pdf` p.2 (0.0936), [S5] `python_study_notes.pdf` p.2 (0.0761) | The selected documents do not contain enough information to answer this question. | 79460.8 | **PASS** | Passed all checks. |
| `eval_09_insufficient_scoped_miss` | `insufficient_evidence` | Insufficient evidence within q3_budget_memo.pdf (password hashing is not mentioned in t... (None (insufficient evidence)) | [S1] `q3_budget_memo.pdf` p.1 (0.183), [S2] `q3_budget_memo.pdf` p.2 (0.109) | The selected documents do not contain enough information to answer this question. | 12390.89 | **PASS** | Passed all checks. |
| `eval_10_unrelated_sourdough` | `unrelated` | Insufficient evidence: cooking/baking recipes are completely unrelated to the indexed d... (None (insufficient evidence)) | [S1] `q3_budget_memo.pdf` p.1 (0.1226), [S2] `nexora_architecture_guide.pdf` p.2 (0.1034), [S3] `q3_budget_memo.pdf` p.2 (0.0865), [S4] `python_study_notes.pdf` p.1 (0.0732), [S5] `nexora_architecture_guide.pdf` p.3 (0.0555) | The selected documents do not contain enough information to answer this question. | 11837.33 | **PASS** | Passed all checks. |

---

## 6. Observed Failures, Limitations & Improvement Recommendations

1. **Citation Parser Mismatch on Real Gemini Output (Observed Failure in `eval_01`–`eval_05`):**
   - **Root Cause:** `services/rag_service.py:284` formats context headers as `[Source 1 | File: q3_budget_memo.pdf | Doc ID: ... | Page: 1 | Chunk: 0]`, and live `gemini-2.5-flash` echoed that pipe-delimited header (`[Source 1 | File: q3_budget_memo.pdf | Page: 1]`) on `eval_01`–`eval_05`. However, `_SOURCE_CITATION_RE` (`services/rag_service.py:105`) only matches bare `r"\[Source\s+(\d+)\]"`, causing `RAGService` to return `cited_source_numbers=[]` (`cited=0`) even when the model accurately cited the retrieved source.
   - **Recommendation:** Update `_SOURCE_CITATION_RE` in a follow-up fix to accept optional pipe metadata (`r"\[Source\s+(\d+)(?:\s*\|[^\]]*)?\]"`), and instruct the LLM in `RAG_SYSTEM_INSTRUCTION` to use compact `[Source N]` tags only.
2. **Live Gemini Latency Variance (`~11.2s` to `~79.5s`):**
   - **Root Cause:** Local embedding + ChromaDB retrieval averaged only `4.86 ms` in `mode=mocked`; `99.98%` of `mode=live` latency (`24,984.65 ms` avg, peaking at `79,460.8 ms` on `eval_08`) came from Gemini 2.5 Flash inference / API rate-limit backoff.
   - **Recommendation:** Expose an explicit `thinking_budget` (where supported by the SDK) or user-facing latency indicator in `Ask My Documents` and keep `RAG` temperature low (`0.2`).
3. **Evaluation & Offline Simulator Limitations:**
   - The offline simulator (`_GroundedContextModelsAPI` in `evaluation/rag_evaluator.py`) uses deterministic lexical stem/clause coverage (`>= 60%` overall query coverage, `>= 50%` clause coverage, and `>= 2` meaningful query terms co-occurring in at least one retrieved sentence) to validate retrieval grounding offline. It is **not** equivalent to Gemini semantic reasoning: paraphrased queries with synonyms that do not share lexical stems may trigger conservative insufficient-context refusals offline, whereas false premises sharing most corpus words in a single clause would require LLM reasoning (covered in `mode=live`).
   - The 10-case dataset uses 3 focused synthetic PDFs (`7` pages total); large corpora (`100+` pages) may introduce higher top-k noise and require tuning `DEFAULT_RAG_TOP_K` (`5`) or adding a similarity threshold filter in `RAGService` (similar to `SemanticSearchService.default_min_similarity = 0.20`). Currently `eval_10` still forwards `top_k=5` chunks with similarities `0.0555`–`0.1226` to Gemini instead of short-circuiting below a minimum cosine similarity threshold.
   - Live Gnani STT integration (`test_live_gnani_stt_connectivity`) was skipped because no `GNANI_API_KEY` is configured in this workspace.
