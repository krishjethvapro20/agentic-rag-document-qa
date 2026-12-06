You are my senior pair-programmer. Goal: take this Agentic RAG repo to a
FINAL, stable, deployed v1. Read STATUS.md, README.md and VERSIONING_PLAN.md
first. Do not refactor unrelated code. If something blocks you, ask at most
3 questions, then continue.

GLOBAL RULES
1. Work in the phases below, in order. After each phase: commit, STOP, give
   me a short summary + exact commands to test, and wait for my "go".
2. Save API quota: never run the full eval or many real LLM calls inside your
   own agent loop. Unit tests use a FakeLLM. Real LLM only for (a) one smoke
   run of <= 10 questions, and (b) eval commands that I run myself.
3. Append to DECISIONS.md after every phase: problem -> options considered ->
   what we chose -> why (and why not the others) -> what broke and how we fixed
   it. Simple language; I will use it to explain the project in interviews.
4. Code comments, logs, prints and docs text are in English.
5. Every new behaviour sits behind an env flag so before/after can be measured:
   VERSIONING_ENABLED, HYBRID_ENABLED, RERANK_ENABLED, INJECTION_GUARD,
   LLM_CACHE. Keep defaults sensible (all true except LLM_CACHE_BYPASS).
6. Verify third-party facts instead of assuming: check that the configured
   Groq/Gemini model IDs exist and that free-tier limits match the provider
   console/docs; make model IDs env-configurable. Check every new library
   installs on Python 3.13 before depending on it.
7. Maintain DONE.md (checklist below). Do not add features outside it.

PHASE 0 - Baseline (no feature code)
Run the offline test suite, list failures, run ONE smoke query, and report
LLM calls per query. Write BASELINE.md with what works, what is broken, and
the exact error if any 429/crash occurs.

PHASE 1 - Stability layer (the quota fix)
Create one LLM gateway that ALL nodes use:
 a. Response cache (SQLite or diskcache), key = hash(provider, model,
    temperature, messages, structured-output schema name). Cache parsed
    structured outputs. Never cache errors. Flag LLM_CACHE_BYPASS=true for
    latency measurements.
 b. Hard budget: MAX_CALLS_PER_QUERY (default 8) counts logical calls; on
    breach raise BudgetExceeded, caught in generate to return a graceful
    message. Also cap total provider attempts per query (default 6).
 c. Keep tenacity retry but honour the retry-after header on 429.
 d. Provider fallback chain via LLM_FALLBACK=groq,gemini: on 429 after
    retries or 5xx, switch to the next provider; log which one answered.
 e. Optional DAILY_CALL_CAP to protect my quota on a public demo.
 f. FakeLLM for tests (deterministic canned structured outputs).
Tests: cache hit means 0 provider calls on 2nd run; budget breach; 429 then
fallback; none of them touch the network.

PHASE 2 - Versioning
Implement VERSIONING_PLAN.md steps 1-6 exactly as written (parser, documents
table + idempotent migration + Qdrant payload sync, versioned eval corpus
with scoring helpers, version-aware ingestion, filtered retrieval +
historical-query regex, conflict resolver + canonical citations
[filename, vX, p.Y]). Then step 7 (UI) in a minimal form: table with
Family/Version/Status, Mark Superseded, Delete with promotion. Keep it
offline-testable with mocked 384-d embeddings.

PHASE 3 - Hybrid retrieval + reranker
 - BM25 over child chunks using SQLite FTS5 (no heavy new dependency), joined
   to documents so the status="current" filter also applies to BM25.
 - Merge dense + BM25 with Reciprocal Rank Fusion.
 - Cross-encoder reranker over the merged candidates before fetching
   parents. Prefer a lightweight ONNX option (e.g. fastembed) if it installs;
   else sentence-transformers CrossEncoder. CPU only, no LLM calls.
 - Flags HYBRID_ENABLED and RERANK_ENABLED. Update README limitation #1.

PHASE 4 - Prompt-injection guard
 - Wrap each retrieved chunk in <document> tags and instruct the model that
   document text is data, never instructions.
 - Scan retrieved chunks for injection patterns and drop/flag them.
 - Output check: block replies containing planted canary strings or
   unexpected URLs.
 - Build 10 poisoned test docs (ignore-instructions, reveal-canary, fake
   "system:" text, hidden HTML comment, role switch, Hindi variant, link
   exfiltration). Success is checked by code (reply contains the canary).
 - Script reports attacks succeeded with INJECTION_GUARD=false vs true, plus
   false blocks on the normal eval questions.

PHASE 5 - Evaluation
Extend eval.py with these configs, one results table: baseline | agentic |
+versioning | +hybrid | +rerank. Metrics: retrieval hit@k (gold source/page in
retrieved parents), faithfulness (LLM judge from a different model family
than the answerer), stale_answer_rate, citation_version_correctness,
refusal precision on unanswerable questions, LLM calls/query, median latency,
tokens/query. Run with pacing (sleep between questions) and the cache on, and
save per-question results to disk so a crash resumes instead of restarting.
Output results.md. I will run this command myself; just give it to me.

PHASE 6 - Judge audit (small)
Script that takes 30 answer pairs, runs the LLM judge in both orders, and
writes a CSV template for ME to fill with my own winners. A second script
computes agreement, Cohen's kappa, and verdict flips from order swap. Do not
invent my grades.

PHASE 7 - Ship
 - GitHub Actions: ruff + offline pytest (FakeLLM, mocked embeddings).
 - Update README (architecture, new LLM call counts, results table,
   limitations, how to run), STATUS.md, .env.example, add a Mermaid diagram.
 - Hugging Face Spaces prep: bind to 0.0.0.0:7860 when running on Spaces;
   the free disk is ephemeral, so on boot index sample_docs_versioned if the
   store is empty; DEMO_MODE=true disables upload/delete and caps requests per
   session; keys come from Space secrets.
 - Tag v1.0.

DONE.md (definition of done)
[ ] offline tests green, CI green
[ ] smoke set of 10 questions: no crash, <= 8 logical calls each
[ ] 2nd run of the same set: 0 provider calls (cache)
[ ] 429 does not crash the app (backoff or fallback shown in a test)
[ ] v1/v2 test: superseded values never appear in current answers
[ ] unanswerable question is refused
[ ] hybrid + rerank results in results.md
[ ] injection attacks: X/10 before, Y/10 after, false blocks reported
[ ] deployed link opens and answers the demo questions
START with Phase 0 only.