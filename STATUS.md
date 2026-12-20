# Project status

Version-aware Agentic RAG for document Q&A (text, tables, audio).
The code is the source of truth. Final evaluation numbers live in
`README.md` and `eval/results/REPORT.md`.

## Pipeline (LangGraph)

1. `summarize_check`: compresses long chat history (only above ~3000 tokens).
2. `planner`: input guard, query rewrite and decomposition into sub-queries.
3. `retrieve_worker`: parallel retrieval workers (LangGraph `Send`, map-reduce).
   Dense (bge-small) + BM25, merged with RRF, then cross-encoder rerank,
   then parent-chunk expansion from SQLite.
4. `grader`: batched relevance grading (CRAG style).
5. `reframe`: query rewrite and one retry when context is insufficient.
6. `generate`: answer with citations, citation verification, PII redaction and
   a trust label. Refusals go through a guard end node.

## Key settings

- PARENT_TOKENS = 1000 (overlap 100), CHILD_TOKENS = 200 (overlap 20)
- CHILD_TOP_K = 6 (reranked children passed on)
- MAX_RETRIES = 1
- MAX_SUB_QUERIES = 3
- Models: Groq `openai/gpt-oss-20b` (fast steps), `openai/gpt-oss-120b` (answer).
  Gemini is an optional fallback via `LLM_FALLBACK`.

## Versioning

Documents are grouped by family and version. Only the current version is
retrieved by default; older versions are marked superseded and are used only
for history questions. Rules reject duplicates, and deleting the current
version promotes the previous one.

## Defaults

`DIRECT_ROUTE`, `SEMANTIC_CACHE` and `LOW_CONFIDENCE_REFUSAL` are off by default.
The input guard and PII redaction are on by default.

## Known limits

- No authentication, roles or per-user document isolation.
- Streaming in the UI is simulated (the final answer is split into words).
- Evaluation uses a small hand-built corpus; see the README for the honest limits.
