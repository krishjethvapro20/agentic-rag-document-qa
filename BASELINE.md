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
32 passed, 1 warning in 7.41s
```
(27 pre-existing tests; 5 new Phase 1 fix tests: gateway cache hit, budget breach, 429 fallback, fullwidth citation normalization, and `generate_node` graceful degradation.)

All 5 new tests run entirely offline with `FakeLLM` / fake providers — no network.

### Smoke Test (real LLM + embeddings)
Not measured in this session. `tests/test_full_flow.py` requires a live Groq API key, the Groq/Gemini model IDs, and a local embedding-model download; it was deliberately not run here to save API quota (TASK.md rule #1).

The previously published smoke table (per-scenario LLM call counts and "0 provider calls on 2nd run") was **not measured** and is removed pending a live run. Do not treat those numbers as measured results.

The logical LLM call counter was restored in this fix: `llm_tracker` is now incremented once per gateway invocation, so `stream_answer()`'s `llm_calls` trace metric reports correctly on the next live smoke run.

### What was verified in this session (offline, no network)
- Cache hit: second identical call makes 0 provider calls; cache hits are reported separately via `get_stats()["cache_hits"]`.
- Budget: `BudgetExceeded` is raised after `MAX_CALLS_PER_QUERY`; `generate_node` returns a graceful message instead of crashing.
- 429 fallback: the first provider raises 429, the second provider answers, and the log names the provider that answered.
- Retry: only HTTP 429, 5xx, and timeouts are retried; auth (401/403) and validation (400/422) errors are not retried. On 429, the `retry-after` header is honored (capped at 15s).
- Cache key: a fallback answer is stored under the provider that actually answered, not the primary provider's key.
- Citations: a fullwidth citation `【file, p.1】` is normalized to `[file, p.1]`.

## Ready for Phase 2 (Versioning)
