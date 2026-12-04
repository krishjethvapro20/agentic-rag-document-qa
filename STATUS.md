# System Status Report (Current Architecture)

Generated directly from the current codebase.

---

## 1. LangGraph Nodes & Edges

Compiled in `agentic_rag/graph.py` (`build_graph()`), backed by `SqliteSaver` (`data/memory.sqlite` or `${DATA_DIR}/memory.sqlite`):

### Nodes
- `summarize_check` (`agentic_rag/memory.py:summarize_check_node`): Counts message tokens with `tiktoken` (`cl100k_base`). If tokens > `SUMMARY_TRIGGER_TOKENS` and message count > `KEEP_LAST_MESSAGES`, summarizes older messages using the `fast` LLM (`max_tokens=300`) and removes them via `RemoveMessage`.
- `planner` (`agentic_rag/nodes.py:planner_node`): Rewrites the latest user question into a standalone query using chat history/summary and decomposes into 1–3 sub-queries (`MAX_SUB_QUERIES = 3`, defaults to 1; decomposes for comparisons/multi-part questions) using the `fast` LLM (`max_tokens=300`, `PlannerOutput`). Resets `retrieval_results`, `sub_query_results`, `coverage`, and `retry_count`. Bypassed in `BASELINE_MODE=true`.
- `retrieve_worker` (`agentic_rag/nodes.py:retrieve_worker_node`): Runs via parallel retrieval workers (LangGraph `Send`, map-reduce) for each sub-query. Embeds query locally (`BAAI/bge-small-en-v1.5`), queries Qdrant (`child_chunks`, `top_k = CHILD_TOP_K`), and fetches full parent chunks from SQLite (`parents.sqlite`).
- `grader` (`agentic_rag/nodes.py:grader_node`): Evaluates all active sub-queries in a single batched `fast` LLM call (`max_tokens=400`, `BatchGradeOutput`), passing full parent chunk text (capping parent count to stay within prompt budget rather than truncating text). Outputs explicit per-sub-query sufficiency (`sub_query_results`), `coverage` (`sufficient / total`), and `failed_sub_queries`. Bypassed in `BASELINE_MODE=true`.
- `reframe` (`agentic_rag/nodes.py:reframe_node`): Rewrites all `failed_sub_queries` in one batched `fast` LLM call (`max_tokens=300`, `BatchReframeOutput`) and increments `retry_count`.
- `generate` (`agentic_rag/nodes.py:generate_node`): Synthesizes the final answer directly from graded relevant parent chunks of sufficient sub-queries using the `main` LLM (`max_tokens=1500`). Verifies `[filename, p.X]` inline citations against retrieved metadata (`verify_citations`), appends a missing-part note for partial answers, or emits a fixed 2-sentence refusal template when 0 sub-queries are sufficient.

### Edges
- `START` -> `summarize_check` -> `planner`
- `planner` -> `fan_out_retrieval` (conditional `Send` to `retrieve_worker`)
- `retrieve_worker` -> `grader`
- `grader` -> `router_edge`:
  - `BASELINE_MODE=true` -> `"generate"`
  - `failed_sub_queries` empty -> `"generate"`
  - `failed_sub_queries` non-empty and `retry_count < MAX_RETRIES` -> `"reframe"`
  - `retry_count >= MAX_RETRIES` -> `"generate"`
- `reframe` -> `fan_out_retrieval` (conditional `Send` to `retrieve_worker`)
- `generate` -> `END`

---

## 2. Configuration Values (`agentic_rag/config.py`)

- `PARENT_TOKENS = 1000` (`PARENT_OVERLAP = 100`)
- `CHILD_TOKENS = 200` (`CHILD_OVERLAP = 20`)
- `CHILD_TOP_K = 6`
- `MAX_RETRIES = 1`
- `MAX_SUB_QUERIES = 3`
- `SUMMARY_TRIGGER_TOKENS = 3000` (`KEEP_LAST_MESSAGES = 4`)
- `EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"` (`EMBEDDING_DIMENSION = 384`, CPU)
- `QDRANT_COLLECTION_NAME = "child_chunks"`
- `LLM_PROVIDER` default: `"groq"` (supports `"gemini"`)
- `GROQ_FAST_MODEL` default: `"openai/gpt-oss-20b"` (`reasoning_effort="low"`)
- `GROQ_MAIN_MODEL` default: `"openai/gpt-oss-120b"`
- `EVAL_JUDGE_MODEL` default: `"qwen/qwen3.8-27b"`
- `GEMINI_FAST_MODEL` / `GEMINI_MAIN_MODEL` defaults: `"gemini-2.5-flash"`
- Client retries: `max_retries=0` on LLM clients; single `@llm_retry` (`tenacity`, max 3 attempts, 429-aware `custom_wait` capped at 15s).
- `HF_HUB_OFFLINE=1` is set only when `BAAI/bge-small-en-v1.5` is already cached locally (`is_embedding_model_cached()`).

---

## 3. Logical LLM Call Counts

Tracked per node invocation via `LLMCallTracker` (retries do not increment):
- **Standard passing query:** **3 calls** (1 `planner` + 1 `grader` + 1 `generate`)
- **Self-correction query (1 retry):** **5 calls** (1 `planner` + 2 `grader` + 1 `reframe` + 1 `generate`)
- **Unanswerable / 0-coverage refusal:** **4 calls** (1 `planner` + 2 `grader` + 1 `reframe` + 0 `generate` template)
- **Baseline mode (`BASELINE_MODE=true`):** **1 call** (`generate` only)
- **Memory compression (when triggered):** **+1 call** (`summarize_check`)

---

## 4. Repository Files

- `app.py`: Root Gradio 6 launcher (`127.0.0.1:7860`).
- `agentic_rag/config.py`: Env config, hyperparameters, embedding loader/waiter, LLM factory, retry policy, call tracker.
- `agentic_rag/state.py`: `AgentState`, `merge_retrieval_results`, and Pydantic schemas (`PlannerOutput`, `BatchGradeOutput`, `BatchReframeOutput`).
- `agentic_rag/stores.py`: Local Qdrant client (`qdrant/`) and SQLite parent store (`parents.sqlite`).
- `agentic_rag/ingestion.py`: `.pdf` / `.txt` (`page=1`) loader, parent-child chunking, Qdrant/SQLite indexing, `retrieve_parents()`.
- `agentic_rag/memory.py`: Token counting and conversation history compression node.
- `agentic_rag/nodes.py`: Graph nodes, `router_edge`, and `verify_citations()`.
- `agentic_rag/graph.py`: StateGraph assembly, `SqliteSaver`, and `stream_answer()`.
- `agentic_rag/app.py`: Gradio 6 UI (`gr.Blocks`, `gr.Chatbot`, `gr.Accordion` trace, upload/chat handlers).
- `eval.py`: Baseline vs. Agentic benchmark runner (`data_eval/`, `EVAL_JUDGE_MODEL`, `is_refusal()`).
- `eval_set.json`: 16-question benchmark dataset.
- `reset_data.py`: Clears Qdrant and SQLite stores for active `DATA_DIR`.
- `sample_docs/`: Sample `.pdf` and `.txt` documents at repository root.
- `tests/`: Unit tests (`test_fix1_repo_safety.py` through `test_fix7_docs_and_cleanup.py`) and end-to-end smoke test (`test_full_flow.py`).
- `requirements.txt`, `.env.example`, `.gitignore`, `README.md`, `CHANGES.md`, `STATUS.md`: Dependencies, config template, ignore rules, and documentation.
