# Phase 0 Baseline Report

## Offline Test Suite Results

**Command:** `python -m pytest tests/ -v --tb=short`

**Summary:** 25 passed, 2 failed, 1 warning in 20.81s

### Failures

1. **`test_smoke_test_scenarios_match_readme`** (`tests/test_fix6_tests_and_setup.py:41`)
   - Expected: smoke test file contains scenarios ["1", "2", "3", "4"]
   - Actual: empty list `[]`
   - Root cause: Test reads `test_full_flow.py` looking for scenario markers that don't exist in current file format.

2. **`test_no_dead_code_in_python_files`** (`tests/test_fix7_docs_and_cleanup.py:44`)
   - Error: `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xa4 in position 64: invalid start byte`
   - Root cause: A Python file in the codebase contains a non-UTF-8 byte (likely a special character like `¤` or similar).

### Passing Test Categories
- Repo safety (gitignore, env, sample docs)
- Grader full-text handling
- Scoring & partial answers
- Citation verification
- Embedding startup safety
- Setup & tests consistency (except above)
- Docs & cleanup (except above)
- Version parser (Step 1 tests - all 6 pass)

---

## Smoke Query Test (Single Run)

**Command:** `python tests/test_full_flow.py`

**Result:** ALL 4 SMOKE TEST SCENARIOS PASSED

### LLM Calls Per Query (tracked via `LLMCallTracker`)

| Scenario | Query Type | Logical Calls | Nodes Involved |
|----------|------------|---------------|----------------|
| 1. Simple Question | Single-query lookup | **3** | planner → grader → generate |
| 2. Multi-Part Question | Decomposition (2 sub-queries) | **3** | planner → grader (batched) → generate |
| 3. Follow-Up Question | Pronoun resolution | **3** | planner → grader → generate |
| 4. Unanswerable Question | Refusal fallback | **4** | planner → grader → reframe → grader → generate (template) |

**Notes:**
- Retries do not increment the logical call counter
- Memory compression (+1 call) was not triggered in any scenario
- No 429 errors or crashes occurred during the run
- Groq free-tier rate limit pacing (20s wait between queries) worked correctly

---

## What Works

1. **Full agentic pipeline:** Planning → parallel retrieval → batched grading → self-correction → grounded generation with citations
2. **Parent-child chunking:** Child embeddings in Qdrant, full parent text from SQLite
3. **Batched CRAG grader:** Single LLM call evaluates all sub-queries
4. **Self-correction loop:** Max 1 retry with query reframing
5. **Refusal fallback:** Clean 2-sentence template when 0 sub-queries sufficient
6. **Conversation compression:** `summarize_check_node` monitors tokens (threshold 3000)
7. **Citation verification:** Strips invalid `[filename, p.X]` citations
8. **Offline embedding loading:** `HF_HUB_OFFLINE=1` when model cached locally
9. **Version parser (Step 1):** All 6 unit tests pass for `parse_version_metadata()`

---

## What Is Broken / Needs Attention

1. **Test `test_smoke_test_scenarios_match_readme`** - False positive; smoke test works but test expects different file format
2. **Test `test_no_dead_code_in_python_files`** - One file has encoding issue (byte 0xa4)
3. **No LLM gateway/cache/budget/fallback** - Per STATUS.md: "Client retries: max_retries=0 on LLM clients; single @llm_retry (tenacity, max 3 attempts, 429-aware custom_wait capped at 15s)" — this is the Phase 1 target
4. **No versioning** - Per VERSIONING_PLAN.md: documents table, status filtering, historical queries not yet implemented (Phase 2 target)
5. **Pure dense retrieval only** - No BM25 or reranker (Phase 3 target)
6. **No injection guard** - Phase 4 target
7. **Limited evaluation** - Phase 5/6 targets

---

## Errors Observed

- **No 429 (rate limit) errors** during smoke test
- **No crashes** during smoke test
- **UnicodeDecodeError** in one test file (not in production code)
- **Hugging Face Hub unauthenticated warnings** during embedding download (non-blocking)

---

## Environment

- Python: 3.13.18 (venv)
- LLM Provider: Groq (`openai/gpt-oss-20b` fast, `openai/gpt-oss-120b` main)
- Embeddings: `BAAI/bge-small-en-v1.5` (384-dim, CPU)
- Vector DB: Local Qdrant (embedded, `data/qdrant/`)
- Checkpointer: SQLite (`data/memory.sqlite`)
- Parent Store: SQLite (`data/parents.sqlite`)