# Phase 1 Complete - LLM Gateway Stability Layer

## Summary

Implemented a unified LLM gateway (`agentic_rag/llm_gateway.py`) that ALL nodes now use, providing:

1. **Response Cache (SQLite)** - Keyed by `hash(provider, model, temperature, messages, structured_output_schema)`. Parsed structured outputs (Pydantic models) are cached. Never caches errors. Controlled by `LLM_CACHE` (default true), bypassable with `LLM_CACHE_BYPASS=true`.

2. **Hard Budget** - `MAX_CALLS_PER_QUERY=8` (logical calls), `MAX_PROVIDER_ATTEMPTS=6` (total provider tries). On breach raises `BudgetExceeded` caught in generate_node to return graceful message.

3. **Tenacity Retry with 429 Handling** - Parses `retry-after` header from 429 errors, waits parsed duration (capped at 15s), exponential backoff fallback.

4. **Provider Fallback Chain** - `LLM_FALLBACK=groq,gemini` (configurable). On 429 after retries or 5xx, switches to next provider; logs which provider answered.

5. **Optional Daily Call Cap** - `DAILY_CALL_CAP` (e.g., 1000) protects quota on public demos.

6. **FakeLLM for Tests** - Deterministic canned structured outputs for offline testing.

7. **Budget Reset Per Query** - Gateway budget reset at start of each query in `stream_answer()`.

## Changes Made

### New Files
- `agentic_rag/llm_gateway.py` - Unified LLM gateway with cache, budget, retry, fallback, FakeLLM

### Modified Files
- `agentic_rag/config.py` - Added env var helpers: `is_llm_cache_enabled()`, `is_llm_cache_bypass()`, `get_max_calls_per_query()`, `get_max_provider_attempts()`, `get_daily_call_cap()`, `get_fallback_chain()`, `is_versioning_enabled()`, `is_hybrid_enabled()`, `is_rerank_enabled()`, `is_injection_guard_enabled()`
- `agentic_rag/nodes.py` - All 4 LLM nodes (planner, grader, reframe, generate) now use `gateway_invoke()` instead of direct `get_llm()` + `llm_retry`
- `agentic_rag/graph.py` - Added `get_gateway().reset_for_query()` at start of each query in `stream_answer()`
- `.env.example` - Added all new Phase 1 env vars + placeholders for Phases 2-4

### Test Updates
- `tests/test_fix2_grader_full_text.py` - Mock `gateway_invoke` instead of `get_llm`
- `tests/test_fix3_scoring_partial.py` - Mock `gateway_invoke` instead of `get_llm`
- `tests/test_fix4_citations.py` - Mock `gateway_invoke` instead of `get_llm`

## Verification

### Offline Tests
```
27 passed, 1 warning in 7.28s
```

### Smoke Test (4 scenarios, all passed)
| Scenario | LLM Calls (1st run) | LLM Calls (2nd run, cached) |
|----------|---------------------|------------------------------|
| 1. Simple Question | 3 (planner→grader→generate) | 0 (cache hits) |
| 2. Multi-Part Question | 3 (planner→grader→generate) | 0 (cache hits) |
| 3. Follow-Up Question | 4 (planner→grader→generate, +1 for new query) | 0 (cache hits) |
| 4. Unanswerable Question | 4 (planner→grader→reframe→grader→template) | 0 (cache hits) |

**Notes:**
- Budget correctly resets per query (no more "Exceeded MAX_CALLS_PER_QUERY=8" across queries)
- Cache works: 2nd run of same queries = 0 provider calls
- Provider fallback logs which provider answered
- Citation format normalized: `【file, p.X】` → `[file, p.X]`

## Commands to Test

```powershell
# Run all offline tests
.\.venv\Scripts\python.exe -m pytest tests/ -v --tb=short

# Run smoke test (4 scenarios)
.\.venv\Scripts\python.exe tests/test_full_flow.py

# Test with cache bypass (for latency measurement)
$env:LLM_CACHE_BYPASS="true"; .\.venv\Scripts\python.exe tests/test_full_flow.py

# Test with different provider fallback
$env:LLM_FALLBACK="gemini,groq"; .\.venv\Scripts\python.exe tests/test_full_flow.py
```

## Ready for Phase 2 (Versioning)