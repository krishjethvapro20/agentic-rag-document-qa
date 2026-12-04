# Agentic RAG Document Q&A System — Status Report

---

## 1. OVERVIEW

This application is an autonomous multi-step Document Q&A system that processes uploaded PDF and plain text documents to answer complex user queries. Instead of standard single-shot vector lookup, it orchestrates a stateful LangGraph pipeline comprising conversation memory compression, query rewriting and decomposition, parallel map-reduce retrieval, Corrective RAG (CRAG) chunk grading, self-correction query reframing, and sentence-level fact refinement. It serves users through a local Gradio web UI featuring streaming token generation, persistent session histories, and a real-time collapsible agent reasoning trace.

---

## 2. TECH STACK

- **Language & Runtime:** Python 3.13 (Repository virtual environment configured with Python 3.13.7; runtime machine detected with Python 3.14).
- **Core Orchestration:**
  - `langchain==1.4.6`
  - `langchain-core==1.6.12`
  - `langchain-community==0.4.2`
  - `langgraph==1.2.16`
  - `langgraph-checkpoint-sqlite==3.1.2`
- **LLM Providers & Exact Model Names:**
  - Configurable via `LLM_PROVIDER` in `.env` (`groq` or `gemini`).
  - **Groq:** `langchain-groq==1.1.3`. Default model in `config.py` is `qwen/qwen3.8-27b` (overridable via `GROQ_MODEL`; note that `.env.example` suggests `llama-3.3-70b-versatile`).
  - **Gemini:** `langchain-google-genai==4.4.2`. Model in `config.py` is `gemini-2.5-flash` (overridable via `GEMINI_MODEL`).
- **Embedding Model:**
  - `BAAI/bge-small-en-v1.5` (384 dimensions) via `langchain-huggingface==1.2.3` and `sentence-transformers==6.1.0`.
  - **Execution Location:** 100% local on CPU (`model_kwargs={"device": "cpu"}`). Zero remote API requests.
- **Vector Database & Storage:**
  - `qdrant-client==1.19.1` running in **embedded local persistent mode** (disk directory at `./data/qdrant`, collection `child_chunks` with Cosine distance).
  - `sqlite3` for parent chunks (`data/parents.sqlite`) and conversation memory checkpointer (`data/memory.sqlite`).
- **Document Processing & Tokenization:**
  - `pypdf==6.21.1` (`PyPDFLoader`)
  - `tiktoken==0.14.0` (`cl100k_base` encoding)
- **UI Framework:**
  - `gradio==6.30.0` and `gradio-client==2.7.2` (`gr.Blocks` architecture).
- **Reliability & Validation:**
  - `pydantic==2.14.1`
  - `tenacity==9.1.4`
  - `python-dotenv==1.2.4`

---

## 3. FILE STRUCTURE

```text
AGENTIC RAG/
│
├── .env                              # Active configuration containing API keys and provider settings
├── .env.example                      # Template configuration file with placeholder keys
├── .gitignore                        # Git exclusion rules (.venv, data, logs, cache)
├── all_logs.txt                      # [DUPLICATED] Consolidated raw text log copied from logs/ directory
├── app.py                            # [WRAPPER] Root entry-point launching agentic_rag.app
├── create_16page_doc.py              # [STANDALONE/EXTRA] Generates 16-page distributed systems PDF via reportlab
├── create_comprehensive_docs.py      # [STANDALONE/EXTRA] Generates 5-page ML and Cloud PDFs via reportlab
├── eval.py                           # Automated benchmark evaluating Naive RAG vs Agentic RAG
├── eval_set.json                     # 16 benchmark evaluation questions with ground truth
├── README.md                         # Architecture documentation, resume mapping, and setup guide
├── requirements.txt                  # Pinned Python package dependencies
├── reset_data.py                     # Maintenance script to purge SQLite DBs and Qdrant storage
├── run_all_tests.py                  # Test suite runner executing test cases T1 through T9
├── test_full_flow.py                 # Smoke test running 5 pipeline scenarios end-to-end
├── test_phase1.py                    # [OBSOLETE] Early Phase-1 test script requiring unlisted reportlab package
│
├── agentic_rag/                      # Core application package
│   ├── __init__.py                   # Package initialization declaring __version__ = "0.1.0"
│   ├── app.py                        # [PRIMARY UI] Gradio 6 interface, event streaming, trace display
│   ├── config.py                     # Hyperparameters, directories, LLM factory, and tenacity retry decorator
│   ├── graph.py                      # LangGraph StateGraph assembly, compilation with SqliteSaver, stream_answer
│   ├── ingestion.py                  # Document loading (.pdf, .txt), SHA-256 deduplication, parent-child chunking
│   ├── memory.py                     # Tiktoken token tracker, context compression, RemoveMessage pruner
│   ├── nodes.py                      # Node implementations (planner, worker, grader, reframe, refine, generate)
│   ├── state.py                      # AgentState TypedDict and Pydantic schemas (PlannerOutput, GradeOutput, RefineOutput)
│   └── stores.py                     # Qdrant client singleton, SQLite parent/doc_hash tables and queries
│
├── data/                             # Local persistent storage folder
│   ├── memory.sqlite*                # SQLite checkpointer database storing LangGraph multi-turn message state
│   ├── parents.sqlite                # SQLite database storing raw parent chunk texts and doc_hashes
│   ├── qdrant/                       # Embedded Qdrant database directory storing child vector indexes
│   └── sample_docs/                  # Test corpus (4 PDFs, 1 prompt injection TXT file)
│
└── logs/                             # Test results and raw execution logs
    ├── summary_results.json          # Structured execution metrics (latency, LLM calls, pass/fail status)
    └── test_1_simple_factual.log ... # Individual log files for tests T1 through T9
```

### Unused, Duplicated, or Obsolete Files
- **`app.py` (root) vs `agentic_rag/app.py`:** Root `app.py` is a 42-line launcher wrapper around `agentic_rag/app.py`. Both files contain standalone runnable `if __name__ == "__main__":` launch blocks.
- **`all_logs.txt`:** Exact text concatenation of `logs/test_*.log`; completely redundant.
- **`test_phase1.py`:** Early phase-1 development test that duplicates PDF generation logic and imports `reportlab`, which is not present in `requirements.txt`.
- **`create_comprehensive_docs.py` & `create_16page_doc.py`:** One-off generation scripts whose output files are already checked into `data/sample_docs/`.

---

## 4. LANGGRAPH WORKFLOW

### State Schema (`AgentState` in `agentic_rag/state.py`)
```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]           # Multi-turn chat history managed by LangGraph reducer
    summary: str                                     # Compressed running summary of older turns
    query: str                                       # Standalone rewritten user query
    sub_queries: List[Any]                           # List of decomposed sub-queries (1 to 4)
    retrieval_results: Annotated[List[Dict[str, Any]], operator.add] # Map-reduce aggregated search results
    failed_sub_queries: List[Dict[str, Any]]         # Sub-queries that failed relevance threshold with missing_info
    refined_context: List[Dict[str, Any]]            # Extracted factual sentences with source and page attribution
    evaluation_score: float                          # Average relevance score (0.0 to 1.0)
    retry_count: int                                 # Current reframe loop retry count
    insufficient_context: bool                       # Flag set when documents do not contain needed facts
    llm_call_count: int                              # Total LLM calls executed during the question
    allow_only_1_reframe: bool                       # Early-stop indicator for completely ungrounded queries
```

### Registered Nodes
| Node Name | Function & Location | Core Responsibility | External Calls (LLM / Embed / DB) |
|---|---|---|---|
| `summarize_check` | `summarize_check_node` (`agentic_rag/memory.py`) | Inspects token length of `messages`. If tokens > 3,000 and messages > 4, summarizes older turns into 2-4 sentences and emits `RemoveMessage` operations. | **LLM:** 1 call (only if triggered, temp=0.0).<br>**Embed:** None.<br>**DB:** Managed by LangGraph checkpointer. |
| `planner` | `planner_node` (`agentic_rag/nodes.py`) | Resolves pronouns from history/summary, writes standalone query, decomposes into 1–4 sub-queries. Resets transient search fields. | **LLM:** 1 call (`PlannerOutput` structured output, temp=0.0).<br>**Embed:** None.<br>**DB:** None. |
| `retrieve_worker` | `retrieve_worker_node` (`agentic_rag/nodes.py`) | Individual map worker dispatched for each sub-query. Retrieves child vectors and resolves parent texts. | **LLM:** None.<br>**Embed:** 1 local CPU embedding call per sub-query (`bge-small-en-v1.5`).<br>**DB:** 1 Qdrant vector query + 1 SQLite parent lookup. |
| `grader` | `grader_node` (`agentic_rag/nodes.py`) | Batched CRAG grader. Discards stale attempts, evaluates chunk relevance per sub-query, computes average relevance score. | **LLM:** $N$ calls (1 call per sub-query using `GradeOutput`, temp=0.0).<br>**Embed:** None.<br>**DB:** None. |
| `reframe` | `reframe_node` (`agentic_rag/nodes.py`) | Self-correction node. Takes failed sub-queries and reformulates them targeting `missing_info`. Increments `retry_count`. | **LLM:** $M$ calls (1 call per failed sub-query, temp=0.0).<br>**Embed:** None.<br>**DB:** None. |
| `refine` | `refine_node` (`agentic_rag/nodes.py`) | Takes relevant parent chunks from latest attempt, splits into sentences (up to 25), and extracts factual sentence IDs. | **LLM:** 1 call (`RefineOutput` structured output, temp=0.0).<br>**Embed:** None.<br>**DB:** None. |
| `generate` | `generate_node` (`agentic_rag/nodes.py`) | If context is sufficient, synthesizes answer with inline citations `[file, p.X]`. If insufficient, outputs a 2-sentence fallback directly without calling LLM. | **LLM:** 1 call (if sufficient) OR 0 calls (if insufficient fallback).<br>**Embed:** None.<br>**DB:** None. |

### Edges & Routing Conditions
- **`START -> summarize_check`**: Direct edge.
- **`summarize_check -> planner`**: Direct edge.
- **`planner -> fan_out_retrieval`**: Conditional fan-out mapping via `Send("retrieve_worker", {"sub_query": ..., "sub_query_id": ..., "attempt": ...})` for each sub-query.
- **`retrieve_worker -> grader`**: Direct reducer edge into `grader` (results aggregated via `operator.add`).
- **`grader -> router_edge`**: Conditional routing logic:
  - If `evaluation_score >= 0.70` $\rightarrow$ Routes to `"refine"`
  - If `evaluation_score < 0.70` and `retry_count < effective_max_retries` (where `effective_max_retries` is 1 if `allow_only_1_reframe=True` else 2) $\rightarrow$ Routes to `"reframe"`
  - If `evaluation_score < 0.70` and retries exhausted $\rightarrow$ Routes to `"generate"` (sets `insufficient_context=True`)
- **`reframe -> fan_out_retrieval`**: Conditional fan-out mapping via `Send("retrieve_worker", ...)` dispatching workers only for reformulated sub-queries.
- **`refine -> generate`**: Direct edge.
- **`generate -> END`**: Direct terminal edge.

### Flow Diagram

```text
       [START]
          │
          ▼
   summarize_check (Token monitor & context compression)
          │
          ▼
       planner (Rewrite query & decompose to 1-4 sub-queries)
          │
          ├─────────────────────────┬─────────────────────────┐ (Map: LangGraph Send)
          ▼                         ▼                         ▼
   retrieve_worker           retrieve_worker           retrieve_worker
   (Sub-Query 1)             (Sub-Query 2)             (Sub-Query N)
          │                         │                         │
          └─────────────────────────┼─────────────────────────┘ (Reduce: operator.add)
                                    │
                                    ▼
                                  grader (Batched CRAG evaluation)
                                    │
                                    ▼
                             / router_edge \
                            /               \
            Score >= 0.70  /                 \ Score < 0.70 & retries < 2
                          ▼                   ▼
                       refine              reframe (Reformulate failed queries)
                          │                   │
                          │                   └────────► [Map to retrieve_worker again]
                          ▼
                       generate (Strict factual synthesis with [file, p.X] citations)
                          ▲
                          │ Score < 0.70 & retries exhausted (Insufficient context path)
                          │
                       generate (2-sentence refusal fallback)
                          │
                          ▼
                        [END]
```

### Parallel Execution Details
- Parallelism is implemented using LangGraph's `Send("retrieve_worker", ...)` API.
- Each sub-query worker executes independently in a separate worker thread.
- Thread safety is maintained by:
  - Double-checked locking around the shared `QdrantClient` (`_qdrant_lock` in `stores.py`).
  - Pre-initialized embedding singleton and compiled graph in `graph.build_graph()`.
  - SQLite checkpointer created with `check_same_thread=False`.
- **Note:** In `grader_node`, chunk grading across sub-queries runs **sequentially in a for loop**, not in parallel.

---

## 5. FEATURE STATUS

| Feature | Status | Implementation Details |
|---|---|---|
| **Document Ingestion** | **IMPLEMENTED** | Supports `.pdf` (via `PyPDFLoader`) and `.txt` (UTF-8). Ingestion in `ingestion.py` computes a SHA-256 binary hash (`doc_id`) and a normalized text content hash (`text_hash`) to ensure strict idempotency. Re-uploading existing files is detected and skipped. Empty files or non-extractable PDFs raise validation errors. OCR is not implemented. |
| **Chunking Strategy** | **IMPLEMENTED** | Hierarchical Parent-Child chunking using `RecursiveCharacterTextSplitter.from_tiktoken_encoder` (`cl100k_base`). Parent chunks: **1,000 tokens** (overlap **100 tokens**). Child chunks: **200 tokens** (overlap **20 tokens**). Parents are assigned a UUID and saved to SQLite; children are tagged with `parent_id` and indexed into Qdrant. |
| **Retrieval** | **IMPLEMENTED** | Top-k: `CHILD_TOP_K = 6`. Cosine distance vector search on child chunks in Qdrant. Unique `parent_id` values are extracted preserving ranking order, and full parent records are retrieved from SQLite. **No cross-encoder reranker** and **no keyword/BM25 hybrid search** exist; retrieval is purely semantic vector search. |
| **Query Rewriting** | **IMPLEMENTED** | Executes in `planner_node` on every user question. Uses running summary and the last 4 messages. Prompt forces production of a `standalone_query` (resolving pronouns) and 1 to 4 `sub_queries` via Pydantic model `PlannerOutput`. |
| **Evaluator / Grading** | **IMPLEMENTED** | CRAG evaluator in `grader_node`. Evaluates retrieved parent chunks (first 1,600 characters) against each sub-query. Evaluates via `GradeOutput` (`relevant: bool`, `rationale: str`, `missing_info: str`). A sub-query is marked sufficient if $\ge 1$ chunk is relevant. `evaluation_score` is the fraction of sufficient sub-queries. Passing threshold is `RELEVANCE_THRESHOLD = 0.70`. |
| **Retry / Self-Correction** | **IMPLEMENTED** | Governed by `router_edge` and `reframe_node`. Max retries: `MAX_RETRIES = 2`. If attempt 0 yields 0.0 relevance and vector similarity is $< 0.45$, `allow_only_1_reframe` caps retries at 1. `reframe_node` rewrites only the failed sub-queries using `missing_info`. |
| **Conversation Memory & Compression** | **IMPLEMENTED** | Multi-turn messages persisted in `data/memory.sqlite` via `SqliteSaver` keyed by `thread_id`. `summarize_check_node` counts tokens with `tiktoken`. When message tokens exceed `SUMMARY_TRIGGER_TOKENS = 3000` and messages exceed `KEEP_LAST_MESSAGES = 4`, older turns are compressed into a 2-4 sentence summary and pruned with `RemoveMessage`. |
| **Fallback on Missing Data** | **IMPLEMENTED** | In `generate_node`, if `insufficient_context=True`, `evaluation_score < 0.70`, or `refined_context` is empty, returns a 2-sentence refusal template without executing an LLM synthesis call: `"I searched the indexed documents for '{query}', but could not find the relevant sections. Specifically, verified details regarding {missing_info} are missing from the current knowledge base."` |
| **Source Citations** | **IMPLEMENTED** | `refine_node` tracks `source` filename and `page` number for each extracted sentence. `generate_node` enforces the prompt instruction: `"CITE EACH SOURCE ONCE PER SENTENCE GROUP OR PARAGRAPH using the format: [filename, p.X]"`. |
| **Final Answer Generation** | **IMPLEMENTED** | In `generate_node`. Strictly conditioned on `refined_context` and summary. System prompt explicitly commands the model not to use outside knowledge and includes a prompt injection defense ignoring instructions embedded within documents. |
| **User Interface** | **IMPLEMENTED** | Gradio 6 `gr.Blocks` in `agentic_rag/app.py`. Features a document uploader with live indexed registry table, multi-turn chat window with token-by-token streaming, "New Chat" session reset button, and an "Agent Reasoning Trace" accordion displaying rewritten query, sub-queries, relevance score/retries, and extracted sources. |

---

## 6. PERFORMANCE & LATENCY PROFILE

### Execution Call Sequence for One Typical Query
1. **Memory Check (`summarize_check`):** Token count via `tiktoken` (CPU). *0 LLM calls* (unless compression threshold $>3000$ tokens is breached).
2. **Query Planning (`planner`):** 1 LLM call to Groq/Gemini with structured output (`PlannerOutput`).
3. **Retrieval (`retrieve_worker`):** For each sub-query ($S$):
   - 1 local embedding calculation (`BAAI/bge-small-en-v1.5` on CPU).
   - 1 Qdrant vector query + 1 SQLite parent fetch.
   - *0 LLM calls*.
4. **Grading (`grader`):** $S$ sequential LLM calls (1 structured call per sub-query evaluating chunk snippets).
5. **Knowledge Refinement (`refine`):** 1 LLM call with structured output (`RefineOutput`) on candidate sentences.
6. **Answer Synthesis (`generate`):** 1 LLM call generating final answer with citations.

### Call Counts
- **Normal Case (Single-topic query, 1 sub-query, 0 retries):**
  - **LLM Calls:** 4 calls (Planner: 1, Grader: 1, Refine: 1, Generate: 1).
  - **Embedding Calls:** 1 local CPU embedding call.
- **Multi-Part Case (e.g., 3 sub-queries, 0 retries):**
  - **LLM Calls:** 6 calls (Planner: 1, Grader: 3, Refine: 1, Generate: 1).
  - **Embedding Calls:** 3 local CPU embedding calls.
- **Worst-Case Scenario (4 sub-queries, 2 reframe retries, context compression active):**
  - **LLM Calls:** Up to **20 LLM calls** (Compression: 1 + Planner: 1 + Attempt 0 Grader: 4 + Reframe 1: 4 + Attempt 1 Grader: 4 + Reframe 2: 4 + Attempt 2 Grader: 4 + Refine: 1 + Generate: 1).
  - *Observed benchmark run:* Test T6 in `logs/summary_results.json` executed **12 LLM calls** taking **162.42 seconds**.

### Root Causes of High Latency
1. **Multiple Sequential LLM Hops:** A standard passing query requires a minimum of 4 sequential LLM round-trips before answering.
2. **Sequential Grader Invocations:** While vector retrieval is parallelized via `Send`, `grader_node` evaluates sub-queries sequentially in a Python `for` loop.
3. **Over-Decomposition:** The planner frequently decomposes simple factual questions into 2 sub-queries (e.g. Test T1 created 2 sub-queries for a single factual question), doubling grading calls.
4. **CPU Embedding Initialization & Computation:** HuggingFace `bge-small-en-v1.5` runs on CPU. PyTorch kernel warmup and embedding inference introduce substantial latency on machines without AVX-512 or GPU acceleration.
5. **Free-Tier Rate Limits & Backoff:** Free tier APIs (Groq/Gemini) trigger HTTP 429 rate limits when hit with bursts of 4-6 consecutive calls, forcing `tenacity` exponential sleep delays (2s to 15s).

---

## 7. UNNECESSARY OR EXTRA CODE

1. **`refine_node` Redundancy:** Running a sentence-level extraction node (`RefineOutput`) *after* the CRAG grader has already validated parent chunks adds an extra LLM call, latency penalty, and failure point. The `generate_node` can synthesize directly from graded parent chunks.
2. **Obsolete Root Launcher `app.py`:** `app.py` in the root simply imports and runs `agentic_rag.app`. Having two executable entry points creates deployment ambiguity.
3. **Unused Standalone Document Generators:** `create_comprehensive_docs.py` and `create_16page_doc.py` generate sample PDFs that already exist permanently in `data/sample_docs/`.
4. **Redundant Log File:** `all_logs.txt` is an exact duplicate concatenation of the files in `logs/`.
5. **Secondary SQLite Hash Table:** In `stores.py`, `doc_hashes` stores normalized text hashes, duplicating the binary SHA-256 deduplication already performed by `parents.doc_id`.

---

## 8. BUGS AND PROBLEMS

1. **Broken Virtual Environment Portability:**
   - `.venv/pyvenv.cfg` hardcodes `home = C:\Users\Krish\AppData\Local\Programs\Python\Python313`.
   - Running `.venv\Scripts\python.exe` on any other machine fails with:
     ```text
     did not find executable at 'C:\Users\Krish\AppData\Local\Programs\Python\Python313\python.exe': The system cannot find the path specified.
     ```
2. **Missing Dependency in `requirements.txt`:**
   - `test_phase1.py`, `create_comprehensive_docs.py`, and `create_16page_doc.py` import `reportlab` (`from reportlab.lib.pagesizes import letter`), but `reportlab` is **not** listed in `requirements.txt`.
3. **Model Name Discrepancy:**
   - In `agentic_rag/config.py`, line 117 specifies:
     ```python
     DEFAULT_GROQ_MODEL: str = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
     ```
   - In `.env.example`, the documented default is `llama-3.3-70b-versatile`. When `GROQ_MODEL` is omitted from `.env`, the system defaults to `qwen/qwen3.8-27b`.
4. **Qdrant Single-Process File Lock Collisions:**
   - Embedded Qdrant (`QdrantClient(path="./data/qdrant")`) uses `portalocker` to acquire exclusive filesystem locks.
   - If `app.py` is running, running `eval.py` or test scripts crashes immediately with:
     ```text
     RuntimeError: Storage folder ...\data\qdrant is already accessed by another instance of Qdrant client.
     ```
   - This exact bug caused the benchmark evaluation (T9) in `logs/summary_results.json` to fail with return code 1.
5. **Gradio Startup Timeout in Automated Tests:**
   - In `run_all_tests.py` (Test T8), the test harness enforces a strict 45-second timeout for UI startup. Because preloading CPU embeddings (`bge-small-en-v1.5`) takes ~110 seconds on standard CPUs, T8 consistently times out and logs `ERROR: Server failed to start within 45s`.
6. **Ungrammatical Fallback Formatting:**
   - In `generate_node`, `missing_info_str` joins raw missing info strings from the grader. As seen in test T6 log, the output was:
     ```text
     "Specifically, verified details regarding All information about the iPhone 16 Pro battery capacity is missing. Specifically, the retrieved chunks do not contain: (1) ... are missing from the current knowledge base."
     ```
   - This created an 8-sentence garbled response that failed the test assertion for clean refusal.
7. **Sequential Evaluation in `grader_node`:**
   - `grader_node` iterates over sub-queries sequentially (`for item in active_results:`), multiplying round-trip latency instead of dispatching evaluations concurrently.
8. **Silent Benchmark Fallback in `eval.py`:**
   - In `eval.py` line 142, if the LLM judge fails or encounters a rate limit, it silently assigns a fallback score of 3/5 (`faithfulness=3, correctness=3`), contaminating benchmark statistics.

---

## 9. CONFIGURATION AND RUNNING

### Environment Variables
- `LLM_PROVIDER`: Selected LLM vendor (`groq` [default] or `gemini`).
- `GROQ_API_KEY`: API authentication key for Groq Cloud.
- `GOOGLE_API_KEY`: API authentication key for Google AI Studio (Gemini).
- `GROQ_MODEL`: (Optional) Explicit model override for Groq.
- `GEMINI_MODEL`: (Optional) Explicit model override for Gemini.
- `HF_HUB_OFFLINE`: Set to `"1"` by application scripts to prevent HuggingFace network ping hangs.
- `TRANSFORMERS_OFFLINE`: Set to `"1"` by application scripts to enforce offline model loading.

### Configuration Files
- `.env`: Active local secrets and model flags.
- `.env.example`: Sanitized configuration template.
- `agentic_rag/config.py`: Hardcoded hyperparameters:
  - `PARENT_TOKENS = 1000`, `PARENT_OVERLAP = 100`
  - `CHILD_TOKENS = 200`, `CHILD_OVERLAP = 20`
  - `CHILD_TOP_K = 6`, `RELEVANCE_THRESHOLD = 0.7`
  - `MAX_RETRIES = 2`, `MAX_SUB_QUERIES = 4`
  - `SUMMARY_TRIGGER_TOKENS = 3000`, `KEEP_LAST_MESSAGES = 4`

### Installation & Execution Commands (Windows PowerShell)

#### 1. Setup Fresh Virtual Environment
```powershell
# Create a fresh venv using local Python 3.13 or 3.14
python -m venv venv
.\venv\Scripts\Activate.ps1

# Upgrade package manager and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install reportlab  # Required for PDF generation scripts
```

#### 2. Configure Environment Variables
```powershell
cp .env.example .env
# Edit .env and supply a valid GROQ_API_KEY or GOOGLE_API_KEY
```

#### 3. Run Verification Tests
```powershell
# Run the complete 5-scenario smoke test
python test_full_flow.py

# Run the comprehensive test suite (ensure no other process locks Qdrant)
python run_all_tests.py
```

#### 4. Launch the Web Interface
```powershell
python app.py
# Open browser to http://127.0.0.1:7860
```

#### 5. Reset Data Stores
```powershell
# Clears Qdrant vector index and SQLite databases for clean testing
python reset_data.py
```

---

## 10. EXPLAIN IT SIMPLY (Interview Summary)

> **How to explain this project to an interviewer in 60 seconds:**
>
> "Standard RAG fails in production because user questions are often vague, multi-part, or contain conversational pronouns like 'it', and single-shot vector searches pull in noisy or incomplete chunks.
> 
> I built an **Agentic RAG Document Q&A system** using **LangGraph**, **Qdrant**, and **Gradio** that replaces blind retrieval with an autonomous reasoning loop:
> 1. **Ingestion & Storage:** Uses **hierarchical Parent-Child chunking**—it embeds small 200-token child chunks for sharp cosine similarity search, but stores 1,000-token parent chunks in SQLite so the LLM gets full surrounding context.
> 2. **Memory & Planning:** Multi-turn chat is tracked with an SQLite checkpointer. A `summarize_check` node monitors tokens with `tiktoken` and compresses old turns when context exceeds 3,000 tokens. The `planner` resolves pronouns and decomposes comparative or multi-part questions into up to 4 sub-queries.
> 3. **Map-Reduce Parallel Retrieval:** Sub-queries are retrieved concurrently via LangGraph `Send` workers.
> 4. **Corrective RAG (CRAG) & Self-Correction:** The `grader` evaluates retrieved chunks against a 0.70 threshold and identifies missing information. If context is lacking, the `reframe` node rewrites the query targeting the missing data and retries.
> 5. **Refinement & Generation:** The `refine` node extracts factual sentences with page numbers, and the `generate` node synthesizes a grounded answer with inline citations `[file, p.X]` or gracefully refuses if the facts do not exist.
>
> The entire system runs on free-tier APIs and local CPU embeddings, featuring an interactive trace UI showing real-time agent reasoning."
