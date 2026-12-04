# Changes & Architecture Modernization Log

This document records the architectural changes, optimizations, bug fixes, and cleanups implemented to transform the Agentic RAG Document Q&A system into a streamlined, high-speed, and production-ready application.

---

## 1. Speed & Latency Optimizations (Part 1)

| Optimization | What Changed | Impact |
|---|---|---|
| **Completely Removed `refine` Node** | Eliminated the sentence-level extraction node (`RefineOutput`). Answer synthesis in `generate_node` now works directly from graded, relevant parent chunks while preserving document source and page numbers. | Saves 1 full LLM call on every passing query and removes unnecessary latency. |
| **Batched CRAG Grading** | Replaced the sequential `for` loop grading sub-queries one-by-one with a single batched LLM call (`BatchGradeOutput`) that grades all sub-queries and their retrieved chunks simultaneously. | Reduces grading from $N$ sequential round-trips to exactly 1 fast LLM call. |
| **Batched Query Reframing** | Replaced individual iterative reframing calls with a single batched LLM call (`BatchReframeOutput`) that rewrites all failed sub-queries at once targeting their missing information. | Reduces self-correction reframe from $M$ sequential calls to 1 fast LLM call. |
| **Conservative Query Planning** | Updated `planner_node` prompt to default to exactly 1 sub-query for standard single-topic queries. Decompositions are strictly capped at `MAX_SUB_QUERIES = 3` and only trigger for explicit multi-part or comparative questions. | Eliminates unnecessary retrieval and evaluation fan-out for simple questions. |
| **Streamlined Retry Budget** | Lowered `MAX_RETRIES` to 1. Queries execute at most one self-correction reframe cycle before gracefully falling back to a clean refusal message. Removed the redundant `allow_only_1_reframe` logic. | Caps worst-case query loop latency and rate-limit vulnerability. |
| **Two-Tier Model Architecture** | Introduced tiered model selection in `config.py`: `GROQ_FAST_MODEL` (`openai/gpt-oss-20b`) for lightweight planning, grading, and reframing; `GROQ_MAIN_MODEL` (`openai/gpt-oss-120b`) for grounded answer synthesis. | Optimizes speed on intermediate hops while preserving high reasoning fidelity on final generation. |
| **Non-Blocking Background Embeddings** | Loaded the local `BAAI/bge-small-en-v1.5` HuggingFace embedding model in a background daemon thread upon application startup. | UI launches immediately without freezing on PyTorch CPU model weights initialization. |
| **Consolidated Retries** | Configured a single, non-stacked `tenacity` retry policy with short exponential backoff (2s to 8s, max 3 attempts) catching 429 rate limits and transient connection issues. | Prevents cascading retry backoffs and runaway delays. |

### Final LLM Call Count Profile
- **Normal Query Path:** **3 LLM calls** (`planner` $\rightarrow$ `grader` $\rightarrow$ `generate`).
- **Retry Path (1 Self-Correction):** **5 LLM calls** (`planner` $\rightarrow$ `grader` $\rightarrow$ `reframe` $\rightarrow$ `grader` $\rightarrow$ `generate`).
- **Unanswerable / Refusal Path:** **3 to 4 LLM calls** (no `generate` LLM call required; direct template emission).
- **Context Compression:** **+1 LLM call** (only when multi-turn history breaches 3,000 tokens).

---

## 2. Accuracy & Reliability Improvements (Part 2)

| Issue | Resolution |
|---|---|
| **Garbled Unanswerable Fallback** | Replaced the raw concatenated missing information strings with a fixed, clean 2-sentence template: *"I could not find enough information in the uploaded documents to answer this question. You can try rephrasing it or uploading a more relevant document."* |
| **Strict Citation Grounding** | Constrained `generate_node` to synthesize strictly from retrieved parent chunks, enforcing inline citations in `[filename, p.X]` format and active prompt-injection defense. |
| **Dynamic Storage Path (`DATA_DIR`)** | Made all storage paths (`qdrant/`, `parents.sqlite`, `memory.sqlite`) dynamically configurable via the `DATA_DIR` environment variable, enabling isolated test and benchmark runs without file lock conflicts. |
| **Evaluation Benchmark Overhaul** | Redesigned `eval.py` to compare `BASELINE_MODE` vs. Agentic RAG over `eval_set.json`. Questions where the LLM judge fails or encounters rate limits are recorded as `judge_failed` and excluded from averages (never assigned arbitrary fallback scores). |

---

## 3. Structural Cleanup & Dependency Pruning (Part 3)

| Action | Files Affected | Reason |
|---|---|---|
| **Deleted Root Duplication** | Removed root-level duplicate launcher code; consolidated into a single clean `app.py` launcher in root referencing `agentic_rag.app`. | Single source of truth for web UI. |
| **Deleted Obsolete Tests** | Removed `test_phase1.py` and consolidated end-to-end tests into `tests/test_full_flow.py`. | Phase-1 test was an unmaintained development relic. |
| **Deleted Redundant Scripts** | Removed `create_comprehensive_docs.py` and `create_16page_doc.py`. | Generated PDFs already exist permanently in `data/sample_docs/`. |
| **Deleted Duplicate Logs** | Removed `all_logs.txt` and purged `logs/` directory. | Redundant raw text dumps. |
| **Pruned Database Schema** | Removed secondary `doc_hashes` table in `stores.py`, relying strictly on deterministic SHA-256 `doc_id` deduplication on the primary `parents` table. | Simplified SQLite schema and eliminated redundant hashing logic. |
| **Updated `.gitignore`** | Added comprehensive rules for `.venv/`, `venv/`, `data/`, `data_eval/`, `logs/`, `eval_results.json`, and `.env`. | Prevents committing runtime caches and large binary vector stores. |

---

## 4. UI Modernization (Part 4)

- **Gradio 6 Interface:** Built a responsive, laptop-friendly interface using `gr.Blocks`.
- **Sidebar Organization:** Multi-file document upload (.pdf, .txt), live Markdown table of indexed documents showing chunk and page counts, and a "New Chat" session reset button.
- **Collapsible Answer Trace:** Clean `<details><summary>🔍 How I answered</summary></details>` section under each assistant reply displaying rewritten queries (if changed), sub-queries, relevance score, retry status, and verified citations.
- **Real-Time Status Badges:** Live execution status driven from the LangGraph streaming generator (`Thinking...`, `Searching documents...`, `Checking relevance...`, `Writing answer...`, `Ready`).
- **Interactive Question Prompts:** 3 pre-configured example question buttons to test simple, multi-part, and comparative queries with a single click.
